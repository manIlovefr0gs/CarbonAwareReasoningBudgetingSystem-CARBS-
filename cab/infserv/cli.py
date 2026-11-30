#!/usr/bin/env python3
"""python main.py infserv: online service, answers questions with the budget of a policy.

For every question the policy picks one budget from (difficulty, CI). The model runs
with exactly this budget, and one record per question is written to --out.
Unlike python main.py eval, this runs the model and needs torch, transformers and a GPU.

The CI is read once at the start and applies to all questions:
  constant    fixed value from --constant-ci
  historical  series from --ci-csv, the current time projected onto --ci-year
  live        ElectricityMaps API, token from ELECTRICITYMAPS_API_TOKEN

Example (50 questions, green CI):
    python main.py infserv --ci-source constant --constant-ci 150 --limit 50 --out outputs/online/online_green.jsonl
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path

from cab.infserv.context_loader import (
    ContextLoader, ContextLoaderConfig, ConstantCIProvider, HistoricalCIProvider, LiveCIProvider, PolicyView,
)
from cab.infserv.inference_service import (
    InferenceService, InferenceConfig, InferenceRequest, HFBackend, NVMLProvider,
)
from cab.loader.electricity import load_series

try:  # token from .env
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("inference_service")

# defaults of the options
ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data" / "results"
POLICY_PATH = ROOT / "outputs" / "policies" / "DE" / "r1-distill-qwen-1.5b" / "level" / "policy.json"
LIMIT = 1                                      # None = all questions
EM_ZONE = "DE"
OUT_PATH = ROOT / "outputs" / "online" / "online_run.jsonl"
CI_CSV = ROOT / "data" / "ci" / "DE-2025-hourly.csv"


def build_requests(results_dir: Path, *, question_field="question", level_field="level",
                   gold_field="gold", limit=None) -> list[InferenceRequest]:
    """One request per distinct question in the *.jsonl files of results_dir."""
    seen: dict[str, dict] = {}
    files = sorted(results_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"Keine *.jsonl in {results_dir}.")
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = rec.get(question_field)
            if q is None or q in seen:
                continue
            seen[q] = {"level": rec.get(level_field), "gold": rec.get(gold_field)}

    items = sorted(seen.items())  # fixed order keeps request_id stable for resume
    if limit is not None:
        items = items[:limit]
    reqs = []
    for i, (q, meta) in enumerate(items):
        lvl = meta["level"]
        reqs.append(InferenceRequest(
            request_id=i, question=q,
            difficulty=int(lvl) if lvl is not None else None,
            gold=str(meta["gold"]) if meta["gold"] is not None else None))
    n_no_level = sum(1 for r in reqs if r.difficulty is None)
    n_no_gold = sum(1 for r in reqs if r.gold is None)
    if n_no_level:
        log.warning("%d/%d Fragen ohne '%s' → difficulty=None (Policy-Lookup schlägt fehl!)",
                    n_no_level, len(reqs), level_field)
    if n_no_gold:
        log.warning("%d/%d Fragen ohne '%s' → correct bleibt None", n_no_gold, len(reqs), gold_field)
    return reqs


def make_provider(args, metric):
    """CI source for --ci-source."""
    if args.ci_source == "constant":
        return ConstantCIProvider(args.constant_ci)
    if args.ci_source == "historical":
        return HistoricalCIProvider(load_series(Path(args.ci_csv), metric), project_year=args.ci_year)
    if args.ci_source == "live":
        return LiveCIProvider(zone=args.em_zone, metric=metric,
                              temporal_granularity=args.em_granularity)
    raise ValueError(args.ci_source)


def main(argv=None) -> None:
    args = parse_args(argv)

    if args.question is not None:
        if args.difficulty is None:
            raise SystemExit("--question braucht --difficulty (1..n), "
                             "damit die Policy ein Budget wählen kann.")
        requests = [InferenceRequest(
            request_id=0, question=args.question, difficulty=int(args.difficulty),
            gold=str(args.gold) if args.gold is not None else None)]
        log.info("Einzelne Aufgabe (difficulty=%d%s)", args.difficulty,
                 ", mit gold" if args.gold is not None else ", ohne gold")
    else:
        requests = build_requests(
            Path(args.results_dir), question_field=args.question_field,
            level_field=args.level_field, gold_field=args.gold_field, limit=args.limit)
        log.info("Requests: %d eindeutige Fragen aus %s", len(requests), args.results_dir)

    policy = PolicyView.from_json(Path(args.policy))
    built = policy.buckets.metric                  # CI metric of the policy
    metric = args.ci_metric or built
    if metric not in ("direct", "lca"):
        raise SystemExit("Die Policy nennt keine CI-Metrik; --ci-metric direct oder lca angeben.")
    if built in ("direct", "lca") and metric != built:
        raise SystemExit(f"--ci-metric {metric} passt nicht zur Policy (gebaut mit {built}); "
                         f"die CI fiele in die falschen Buckets.")
    provider = make_provider(args, metric)
    ci_now = float(provider.current())  # requests have no timestamp, so this CI applies to all
    if args.ci_source == "live":
        log.info("Live-CI %s: %.0f gCO2/kWh (ElectricityMaps)", args.em_zone, ci_now)
    cl = ContextLoader(
        policy, provider,
        ContextLoaderConfig(on_ci_error="fallback", fallback_budget=args.fallback_budget))
    budget_for = cl.as_callable()
    # stored per record, so that CO2 = CI * energy can be computed later
    ci_bucket = int(cl.policy.buckets.assign(ci_now))
    requests = [dataclasses.replace(r, ci_gco2_kwh=ci_now, ci_bucket=ci_bucket) for r in requests]
    log.info("Policy: %d Zellen | %d Difficulty-Stufen | %s",
             len(cl.policy.cells), cl.policy.n_levels, cl.policy.schema_version)

    backend = HFBackend.from_pretrained(args.model)
    service = InferenceService(
        backend, InferenceConfig(seed_base=args.seed_base, temperature=args.temperature),
        energy_provider=NVMLProvider.create())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = service.run_simulation(requests, budget_for, out, resume=not args.no_resume)
    log.info("Fertig: %s → %s", summary, out)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default=RESULTS_DIR, help="folder with items.jsonl (question source)")
    p.add_argument("--policy", default=POLICY_PATH)
    p.add_argument("--out", default=OUT_PATH)
    p.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    p.add_argument("--limit", type=int, default=LIMIT, help="only the first N questions (smoke test)")
    p.add_argument("--question", default=None, help="one task directly; bypasses the JSONL question source")
    p.add_argument("--difficulty", type=int, default=None, help="difficulty 1..n of --question (required with it)")
    p.add_argument("--gold", default=None, help="optional reference answer of --question (for correct)")
    # CI
    p.add_argument("--ci-source", default="live", choices=["constant", "historical", "live"])
    p.add_argument("--em-zone", default=EM_ZONE, help="ElectricityMaps zone with --ci-source live")
    p.add_argument("--em-granularity", default=None,
                   help="temporalGranularity with live, e.g. '5_minutes' or 'hourly' (default: API default)")
    p.add_argument("--constant-ci", type=float, default=400.0, help="CI [gCO2/kWh] with --ci-source constant")
    p.add_argument("--ci-csv", default=CI_CSV, help="with --ci-source historical")
    p.add_argument("--ci-metric", default=None, choices=["lca", "direct"],
                   help="default: the metric the policy was built with")
    p.add_argument("--ci-year", type=int, default=2025)
    p.add_argument("--fallback-budget", type=int, default=8192, help="budget on a CI lookup error")
    # fields, sampling, resume
    p.add_argument("--question-field", default="question")
    p.add_argument("--level-field", default="level")
    p.add_argument("--gold-field", default="gold")
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--no-resume", action="store_true", help="ignore existing records")
    return p.parse_args(argv)