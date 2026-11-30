"""Policy generator.  Usage: python main.py polgen <config> [--model NAME]"""
import argparse
import re
import sys

import numpy as np
import pandas as pd

from cab.loader import electricity, inference
from cab.polgen import artifact, frontier, policy
from cab.polgen.config import ConfigError, config_hash, load_config, resolve, sections


def load_carbon(cfg):
    """Quantile buckets of the policy year; the representative c_k is the mean of the bucket."""
    csv = resolve(cfg, cfg["carbon"]["csv"])
    series = electricity.load_series(csv, cfg["carbon"]["metric"])
    buckets = electricity.quantile_buckets(series, cfg["carbon"]["n_buckets"], "mean")
    return series, buckets, country_of(csv)


def country_of(csv):
    """Country of the CI file from the ElectricityMaps column "Zone id" (e.g. DE); folder under output_dir."""
    head = pd.read_csv(csv, nrows=1, dtype=str, keep_default_na=False)
    columns = [c for c in head.columns if c.lower() == "zone id"]
    zone = head[columns[0]].iloc[0].strip() if len(columns) == 1 and len(head) else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", zone):
        raise electricity.CIError(f"{csv}: Spalte 'Zone id' fehlt oder enthält kein gültiges Länderkürzel "
                                  f"({zone!r}); sie bestimmt den Länderordner unter output_dir")
    return zone


def generate(cfg, model, series, buckets, country):
    data = cfg["data"]
    results_dir = resolve(cfg, cfg["run"]["results_dir"])
    grid, info, report = inference.load(results_dir, model, "train", data["budgets"],
                                        data["judgment"], data["energy"])
    support = frontier.support_points(grid)
    curves, frontier_table = frontier.curves(support)

    ci = np.array(buckets.representatives)
    shares = np.array(buckets.counts) / sum(buckets.counts)
    weights = policy.level_weights(cfg["weights"]["levels"], report["by_level"])
    regions = policy.lambda_path(curves, ci)
    path = policy.path_values(regions, curves, ci, shares, weights)

    carbon = {"csv": cfg["carbon"]["csv"], **series.info()}
    prov = artifact.provenance(config_hash(cfg), sections(cfg), info, inference.fingerprint(grid),
                               report["by_level"], data["budgets"], carbon)
    model_dir = resolve(cfg, cfg["run"]["output_dir"]) / country / model / cfg["weights"]["levels"]
    artifact.guard(model_dir, prov["fingerprint"])

    op = cfg["operating_point"]
    targets = [("peak", "peak.json", 0), ("operating_point", "policy.json", op["tolerance"])]
    for tolerance in op["sensitivity"]:
        targets.append(("sensitivity", f"sens_{tolerance:g}.json", tolerance))
    docs = {}
    for kind, name, tolerance in targets:
        r = policy.select(path, tolerance)
        point = policy.operating_point(path, r, tolerance)
        docs[name] = artifact.build(kind, policy.cells(regions[r], curves, ci), buckets, list(curves),
                                    point, frontier_table, prov)

    for name, doc in docs.items():
        artifact.write_json(model_dir / name, doc)
    path.to_csv(model_dir / "path.csv", index=False)
    policy.all_tables(regions, curves).to_csv(model_dir / "tables.csv", index=False)
    frontier_table.to_csv(model_dir / "frontier.csv", index=False)
    print_summary(info, report, data, series, buckets, shares, frontier_table, path, docs)
    print(f"Artefakte: {model_dir}")


def print_summary(info, report, data, series, buckets, shares, frontier_table, path, docs):
    budgets = data["budgets"]
    print(f"\n==================== {info['model']} ({info['hf_id']})")
    print(f"Urteil: {data['judgment']} | Energie: {data['energy']} | "
          f"Budgets: {budgets[0]}–{budgets[-1]} ({len(budgets)})")
    print(f"Train: {report['n_questions']} Fragen, je Stufe {fmt(report['by_level'])}")
    print(f"Auffälligkeiten: Denkende {fmt(report['stop_reasons'])} | Antwortende {fmt(report['answer_finish'])} | "
          f"Denk-Tokens ≠ Budget {report['think_off_budget']} | {report['records_in_flagged_windows']} Records "
          f"in {report['flagged_windows']} Fenstern mit Verdrängung oder ohne stationären Abschnitt")

    s = series.info()
    print(f"CI: Zone {s['zone']}, {s['metric']}, {s['start'][:10]} bis {s['end'][:10]} ({s['n_hours']} h), "
          f"{len(buckets.counts)} Buckets")
    table = pd.DataFrame({"von": buckets.edges[:-1], "bis": buckets.edges[1:],
                          "c_k": buckets.representatives, "Anteil": shares})
    print(table.round(3).to_string())

    print("Kennlinien je Stufe: Hüllenecken | auf der Front, aber für kein λ wählbar")
    for level, t in frontier_table.groupby("level"):
        hull = t.loc[t["on_hull"], "budget"].tolist()
        unsupported = t.loc[t["on_front"] & ~t["on_hull"], "budget"].tolist()
        print(f"  Stufe {level}: {hull} | {unsupported or '–'}")

    print(f"λ-Pfad: {len(path)} Policies")
    for name, doc in docs.items():
        op = doc["operating_point"]
        if op["tolerance_pp"] == 0:
            label = "genauester Punkt"
        else:
            label = f"höchstens {op['tolerance_pp']:g} pp unter peak"
        print(f"{name}: {label} → Region {op['region']} | "
              f"Genauigkeit {op['train']['acc']:.4f} ({op['vs_peak']['acc_pp']:+.2f} pp) | "
              f"CO₂ {op['train']['co2_g'] * 1000:.4g} mg ({op['vs_peak']['co2_pct']:+.1f} %) | "
              f"Ø Budget {op['train']['mean_budget']:.0f}")

    cells = pd.DataFrame(docs["policy.json"]["cells"])
    matrix = cells.pivot(index="difficulty", columns="ci_bucket", values="budget")
    print("policy.json – Budget je Stufe (Zeile) und CI-Bucket (Spalte, 0 = sauberster):")
    print(matrix.to_string())


def fmt(counts):
    return ", ".join(f"{k}: {v}" for k, v in counts.items()) or "–"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Policy generator")
    parser.add_argument("config", help="path to the config file")
    parser.add_argument("--model", help="only this model from run.models")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        models = cfg["run"]["models"]
        if args.model:
            if args.model not in models:
                raise ConfigError(f"Modell {args.model!r} steht nicht in run.models")
            models = [args.model]
        series, buckets, country = load_carbon(cfg)
        for model in models:
            generate(cfg, model, series, buckets, country)
    except (ConfigError, inference.RecordsError, electricity.CIError, artifact.OutputError) as e:
        sys.exit(f"Abbruch: {e}")
