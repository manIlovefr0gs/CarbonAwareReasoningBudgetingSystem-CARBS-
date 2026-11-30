"""Inputs of the evaluation: output of the policy generator, questions via the loader, CI of the evaluation year."""
import json

import numpy as np
import pandas as pd

from cab.loader import electricity, inference


class EvalError(Exception):
    pass


def read_policies(model_dir):
    """path.csv, tables.csv and the artifacts (peak.json, policy.json, sens_*.json) of a model."""
    if not (model_dir / "path.csv").exists():
        raise EvalError(f"{model_dir}: keine Ausgabe des Policy-Generators")
    points = []
    provenance = None
    buckets = None
    for f in sorted(model_dir.glob("*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        if not str(doc.get("schema_version", "")).startswith("policy/"):
            continue
        if provenance is None:
            provenance = doc["provenance"]
            buckets = doc["ci_buckets"]
        elif doc["provenance"]["fingerprint"] != provenance["fingerprint"]:
            raise EvalError(f"{model_dir}: die Artefakte stammen aus verschiedenen Läufen")
        op = doc["operating_point"]
        points.append({"file": f.name, "tau": op["tolerance_pp"], "region": op["region"], "cells": doc["cells"]})
    if not points:
        raise EvalError(f"{model_dir}: keine Policy-Artefakte")
    points.sort(key=lambda p: p["tau"])
    return {"path": pd.read_csv(model_dir / "path.csv"), "tables": pd.read_csv(model_dir / "tables.csv"),
            "points": points, "provenance": provenance, "buckets": buckets}


def table_matrices(tables, levels, n_buckets, column):
    """All policies as an array region X level X bucket with the column index of the budget."""
    n_regions = int(tables["region"].max()) + 1
    if len(tables) != n_regions * len(levels) * n_buckets:
        raise EvalError("tables.csv ist unvollständig")
    row_of = {d: i for i, d in enumerate(levels)}
    matrices = np.zeros((n_regions, len(levels), n_buckets), dtype=int)
    for t in tables.itertuples(index=False):
        matrices[t.region, row_of[t.level], t.bucket] = column[t.budget]
    return matrices


def check_points(points, matrices, levels, budgets):
    """The table of each artifact must match the rows of its region in tables.csv."""
    row_of = {d: i for i, d in enumerate(levels)}
    for p in points:
        for c in p["cells"]:
            if budgets[matrices[p["region"], row_of[c["difficulty"]], c["ci_bucket"]]] != c["budget"]:
                raise EvalError(f"{p['file']} passt nicht zu tables.csv")


def questions(results_dir, model, split, budgets, judgment, energy, with_natural):
    """Per level, matrices questions × budgets (correct, energy in kWh, tokens); natural as vectors per level."""
    grid, info, _ = inference.load(results_dir, model, split, budgets, judgment, energy)
    grid = grid.assign(budget=grid["budget"].astype(int))
    natural = None
    if with_natural:
        natural, _, _ = inference.load(results_dir, model, split, [None], judgment, energy)
    levels = sorted(int(d) for d in grid["level"].unique())
    data = {"levels": levels, "info": info, "grid": {}, "natural": {}, "n": {}}
    for d in levels:
        g = grid[grid["level"] == d]
        mats = {}
        for name, column in (("correct", "correct"), ("energy", "energy_kwh"), ("tokens", "think_tokens")):
            table = g.pivot(index="sample_id", columns="budget", values=column).sort_index()
            mats[name] = table[budgets].to_numpy(float)
        data["grid"][d] = mats
        data["n"][d] = len(table)
        if natural is not None:
            n = natural[natural["level"] == d].set_index("sample_id").sort_index()
            if list(n.index) != list(table.index):
                raise EvalError(f"natural und Budget-Läufe haben auf Stufe {d} verschiedene Fragen")
            data["natural"][d] = {"correct": n["correct"].to_numpy(float), "energy": n["energy_kwh"].to_numpy(float),
                                  "tokens": n["think_tokens"].to_numpy(float)}
    return data


def check_same_data(info, provenance):
    """The questions and the measurement must be the ones the policies were built with."""
    built = provenance["data"]
    if info["items_sha256"] != built["items_sha256"] or info["measurement_hash"] != built["measurement_hash"]:
        raise EvalError("die Policies wurden mit anderen Fragen oder einer anderen Messung gebaut")


def policy_year(buckets):
    """Share of hours and CI weight per bucket in the policy year, as the generator uses them."""
    counts = np.array(buckets["counts"], float)
    shares = counts / counts.sum()
    return {"shares": shares, "ci_weight": shares * np.array(buckets["representatives"], float)}


def evaluation_year(csv, metric, buckets, zone):
    """Hours of the evaluation year, sorted into the bucket edges of the policy year.

    The CI must come from the zone the policies were built for (zone from provenance.carbon);
    the year may differ.
    ci_weight[k] = share of hours in bucket k times their mean CI; the sum is the annual mean of the CI.
    """
    series = electricity.load_series(csv, metric)
    if series.zone != zone:
        raise EvalError(f"{csv}: CI der Zone {series.zone!r}, die Policies wurden für die Zone {zone!r} gebaut")
    shares, means = electricity.bucket_stats(electricity.CIBucketing.from_dict(buckets), series.ci)
    return {"shares": shares, "ci_weight": shares * np.nan_to_num(means), "ci_mean": float(series.ci.mean()),
            "series": series, "means": means}


def window_factors(folder, model, energy, budgets):
    """Factor measured / attributed energy per run from the data check (evalkit), or None."""
    if not folder:
        return None
    path = folder / f"{model}_energieabgleich.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path, index_col=0)
    table.index = table.index.astype(str)
    column = "faktor_think" if energy == "thinking" else "faktor_gesamt"
    missing = [str(b) for b in budgets + ["natural"] if str(b) not in table.index]
    if missing:
        raise EvalError(f"{path.name}: kein Faktor für {missing}")
    return {"budgets": np.array([table.loc[str(b), column] for b in budgets], float),
            "natural": float(table.loc["natural", column])}
