"""Read the output of the inference generator, for the policy generator and the evaluation.

If the output breaks the contract with the generator, reading aborts.
Anomalies in the measurement are only counted.
"""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

COLUMNS = ["sample_id", "dataset", "level", "budget", "correct", "energy_kwh", "think_tokens",
           "answer_tokens", "stop_reason", "answer_finish", "window_id", "timestamp_utc"]
ENERGY_FIELD = {"total": "energy_kwh", "thinking": "energy_thinking_kwh"}


class RecordsError(Exception):
    pass


def read_jsonl(path):
    """Read a JSONL file; a truncated last line is skipped."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise RecordsError(f"{path}: Zeile {i + 1} ist kein gültiges JSON")
    return rows


def items_sha256(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def run_info(results_dir, model):
    """Header data of the model folder from meta.json."""
    path = Path(results_dir) / model / "meta.json"
    if not path.exists():
        raise RecordsError(f"{path} fehlt – für {model!r} gibt es keinen Generatorlauf")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["model"]["name"] != model:
        raise RecordsError(f"{path}: Modellname {meta['model']['name']!r} statt {model!r}")
    return {
        "model": model,
        "hf_id": meta["model"]["hf_id"],
        "revision": meta["model"]["revision"],
        "datasets": [d["name"] for d in meta["config"]["datasets"]],
        "seed": meta["config"]["run"]["seed"],
        "measurement_hash": meta["measurement_hash"],
        "items_sha256": meta["items_sha256"],
    }


def load(results_dir, model, split, budgets, judgment="measured", energy="total"):
    """One row per (question, run) of a split.

    budgets:  the runs to read; None stands for the natural run.
    judgment: "measured" = judgment from the record, "first_box" = judgment from first_box.jsonl.
    energy:   "total" = thinking and answer phase, "thinking" = thinking phase only.
    """
    if split not in ("train", "test"):
        raise ValueError(f"split muss 'train' oder 'test' sein, nicht {split!r}")
    if judgment not in ("measured", "first_box") or energy not in ENERGY_FIELD:
        raise ValueError(f"unbekannte Einstellung: judgment={judgment!r}, energy={energy!r}")

    results_dir = Path(results_dir)
    info = run_info(results_dir, model)
    items_path = results_dir / "items.jsonl"
    if items_sha256(items_path) != info["items_sha256"]:
        raise RecordsError(f"{items_path} passt nicht zu {model}/meta.json (items_sha256)")
    items = {it["sample_id"]: it for it in read_jsonl(items_path)}
    wanted = {sid for sid, it in items.items() if it["split"] == split}
    if not wanted:
        raise RecordsError(f"keine Fragen mit split={split!r} in {items_path}")
    first_box = None
    if judgment == "first_box":
        first_box = read_first_box(results_dir / model)

    rows = []
    seen = set()
    for budget in budgets:
        if budget is None:
            name = f"Baseline_seed{info['seed']}.jsonl"
        else:
            name = f"WAIT_budget{budget}.jsonl"
        for dataset in info["datasets"]:
            path = results_dir / model / dataset / name
            if not path.exists():
                continue        # missing questions are reported by the check below
            for r in read_jsonl(path):
                check_record(r, path, dataset, budget, info, items, energy)
                if r["sample_id"] not in wanted:
                    continue
                key = (r["sample_id"], budget)
                if key in seen:
                    raise RecordsError(f"{path}: {r['sample_id']} steht doppelt")
                seen.add(key)
                correct = r["correct"]
                if first_box is not None:
                    if key not in first_box:
                        raise RecordsError(f"first_box.jsonl: kein Urteil für {key}")
                    correct = first_box[key]
                rows.append({
                    "sample_id": r["sample_id"],
                    "dataset": r["dataset"],
                    "level": int(r["level"]),
                    "budget": budget,
                    "correct": int(correct),
                    "energy_kwh": float(r[ENERGY_FIELD[energy]]),
                    "think_tokens": int(r["gen_tokens"]) - int(r["answer_tokens"]),
                    "answer_tokens": int(r["answer_tokens"]),
                    "stop_reason": r["stop_reason"],
                    "answer_finish": r["answer_finish"],
                    "window_id": r["window_id"],
                    "timestamp_utc": r["timestamp_utc"],
                })

    missing = [(sid, b) for b in budgets for sid in sorted(wanted) if (sid, b) not in seen]
    if missing:
        raise RecordsError(f"{len(missing)} (Frage, Lauf)-Paare fehlen, z. B. {missing[:3]} "
                           f"– Lauf unvollständig oder Budget nicht gemessen")

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["budget"] = df["budget"].astype("Int64")
    df = df.sort_values(["sample_id", "budget"]).reset_index(drop=True)
    return df, info, make_report(df, wanted, items, results_dir / model)


def read_first_box(model_dir):
    """Judgments when only the first box counts; one line per (question, run) in first_box.jsonl."""
    path = Path(model_dir) / "first_box.jsonl"
    if not path.exists():
        raise RecordsError(f"{path} fehlt – erst die Bewertung der ersten Box im Inference-Generator "
                           f"laufen lassen")
    judgments = {}
    for r in read_jsonl(path):
        key = (r["sample_id"], r["budget"])
        if key in judgments:
            raise RecordsError(f"{path}: {key} steht doppelt")
        if not isinstance(r["correct"], bool):
            raise RecordsError(f"{path}: correct ist kein Wahrheitswert bei {key}")
        judgments[key] = r["correct"]
    return judgments


def check_record(r, path, dataset, budget, info, items, energy):
    where = f"{path} ({r.get('sample_id')})"
    if r.get("model") != info["hf_id"]:
        raise RecordsError(f"{where}: Modell {r.get('model')!r} statt {info['hf_id']!r}")
    if r.get("budget") != budget:
        raise RecordsError(f"{where}: Budget {r.get('budget')!r} statt {budget!r}")
    item = items.get(r.get("sample_id"))
    if item is None:
        raise RecordsError(f"{where}: sample_id fehlt in items.jsonl")
    if r.get("dataset") != dataset or item["dataset"] != dataset or r.get("level") != item["level"]:
        raise RecordsError(f"{where}: Datensatz oder Stufe passt nicht zu items.jsonl")
    if not isinstance(r.get("correct"), bool):
        raise RecordsError(f"{where}: correct ist kein Wahrheitswert")
    field = ENERGY_FIELD[energy]
    e = r.get(field)
    if isinstance(e, bool) or not isinstance(e, (int, float)) or not math.isfinite(e) or e <= 0:
        raise RecordsError(f"{where}: {field}={e!r} ungültig")


def make_report(df, wanted, items, model_dir):
    """Count anomalies; they do not abort."""
    natural = df["budget"].isna()
    stop_reasons = Counter()
    for is_natural, reason in zip(natural, df["stop_reason"]):
        regular = ("think_end", "eos") if is_natural else ("budget",)
        if reason not in regular:
            stop_reasons[reason] += 1
    answer_finish = Counter(f for f in df["answer_finish"] if f != "stop")
    grid = df[~natural]
    off_budget = (grid["think_tokens"] != grid["budget"]) & (grid["stop_reason"] == "budget")

    flagged = flagged_windows(model_dir)
    hits = [key for key in zip(df["window_id"], df["timestamp_utc"]) if key in flagged]
    levels = Counter(int(items[sid]["level"]) for sid in wanted)
    return {
        "n_questions": len(wanted),
        "by_level": dict(sorted(levels.items())),
        "stop_reasons": dict(sorted(stop_reasons.items())),
        "answer_finish": dict(sorted(answer_finish.items())),
        "think_off_budget": int(off_budget.sum()),
        "flagged_windows": len(set(hits)),
        "records_in_flagged_windows": len(hits),
    }


def flagged_windows(model_dir):
    """Windows with preemption or without a steady section, as (window_id, start of the thinking phase).

    The same window_id can appear in two window files (windows.jsonl, windows16k.jsonl);
    the start time tells them apart, and a record carries the start time of its window.
    """
    flagged = set()
    for path in sorted(Path(model_dir).glob("windows*.jsonl")):
        rows = read_jsonl(path)
        start = {w["window_id"]: w.get("t_start_utc") for w in rows if w.get("phase") == "think"}
        for w in rows:
            if w.get("steady") is False or (w.get("preemptions") or 0) > 0:
                flagged.add((w["window_id"], start.get(w["window_id"])))
    return flagged


def fingerprint(df):
    """Hash over question, budget, judgment and energy of the rows read."""
    rows = []
    for r in df.itertuples(index=False):
        budget = None if pd.isna(r.budget) else int(r.budget)
        rows.append([r.sample_id, budget, int(r.correct), float(r.energy_kwh)])
    rows.sort(key=lambda x: (x[0], -1 if x[1] is None else x[1]))
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()
