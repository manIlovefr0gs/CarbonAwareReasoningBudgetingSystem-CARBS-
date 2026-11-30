"""Lambda path: all policies that the weighted sum can produce, and the selection by tolerance.

For each cell (level d, CI bucket k), pi(d,k) = argmax_n a(d,n) - lambda*E(d,n)*c_k. As lambda grows, the
cell switches at lambda = s_j / c_k to the next cheaper vertex of its measured curve (s_j = marginal rate).
Between two such switch points the whole table stays the same; each of these regions is
a policy. Region 0 (lambda = 0) picks the most accurate budget per level and is called peak.
"""
import numpy as np
import pandas as pd


def level_weights(mode, n_by_level):
    """Weight per level: equal ("level"), by number of training questions ("questions") or as a fixed
    mix over the levels 0-6, proportional to "middle": min(d+1, 7-d), "easy": 7-d, "hard": d+1."""
    if mode == "level":
        raw = {d: 1 for d in n_by_level}
    elif mode == "questions":
        raw = dict(n_by_level)
    elif mode == "middle":
        raw = {d: min(d + 1, 7 - d) for d in n_by_level}
    elif mode == "easy":
        raw = {d: 7 - d for d in n_by_level}
    elif mode == "hard":
        raw = {d: d + 1 for d in n_by_level}
    else:
        raise ValueError(f"unbekannte Gewichtung {mode!r}")
    total = sum(raw.values())
    return {d: w / total for d, w in raw.items()}


def lambda_path(curves, ci):
    """List of regions; each with lam_lo, lam_hi and table = index of the hull vertex per cell."""
    switches = []
    for d, c in curves.items():
        for k in range(len(ci)):
            for s in c["rates"]:
                switches.append((s / ci[k], d, k))
    switches.sort()

    table = {}
    for d, c in curves.items():
        for k in range(len(ci)):
            table[(d, k)] = len(c["budgets"]) - 1
    regions = [{"lam_lo": 0.0, "table": dict(table)}]
    i = 0
    while i < len(switches):
        lam = switches[i][0]
        # switch points that coincide numerically count as one
        while i < len(switches) and switches[i][0] <= lam * (1 + 1e-12):
            d, k = switches[i][1], switches[i][2]
            table[(d, k)] -= 1
            i += 1
        regions[-1]["lam_hi"] = lam
        regions.append({"lam_lo": lam, "table": dict(table)})
    regions[-1]["lam_hi"] = float("inf")
    return regions


def path_values(regions, curves, ci, shares, weights):
    """Expected values per region on the training questions in the policy year: mean over the cells with weight w_d * w_k."""
    rows = []
    for r, region in enumerate(regions):
        acc = energy = co2 = budget = 0.0
        for (d, k), j in region["table"].items():
            w = weights[d] * shares[k]
            c = curves[d]
            acc += w * c["acc"][j]
            energy += w * c["energy"][j]
            co2 += w * c["energy"][j] * ci[k]
            budget += w * c["budgets"][j]
        rows.append({"region": r, "lam_lo": region["lam_lo"], "lam_hi": region["lam_hi"],
                     "acc": acc, "co2_g": co2, "energy_kwh": energy, "mean_budget": budget})
    return pd.DataFrame(rows)


def select(path, tolerance):
    """Cheapest region whose training accuracy is at most `tolerance` pp below peak."""
    acc = path["acc"].to_numpy()
    ok = np.flatnonzero(acc >= acc[0] - tolerance / 100 - 1e-12)
    return int(ok[-1])


def cells(region, curves, ci):
    """One row per cell: budget and expected values on the training questions."""
    rows = []
    for (d, k), j in sorted(region["table"].items()):
        c = curves[d]
        rows.append({"difficulty": d, "ci_bucket": k, "budget": int(c["budgets"][j]),
                     "ci_repr_gco2_kwh": float(ci[k]), "expected_acc": float(c["acc"][j]),
                     "expected_energy_kwh": float(c["energy"][j]),
                     "expected_co2_g": float(c["energy"][j] * ci[k])})
    return rows


def all_tables(regions, curves):
    """Budget of every cell in every region, for tables.csv."""
    rows = []
    for r, region in enumerate(regions):
        for (d, k), j in sorted(region["table"].items()):
            rows.append({"region": r, "level": d, "bucket": k, "budget": int(curves[d]["budgets"][j])})
    return pd.DataFrame(rows)


def operating_point(path, r, tolerance):
    """Description of the chosen region for the artifact (values on the training questions in the policy year)."""
    row = path.iloc[r]
    peak = path.iloc[0]
    return {
        "rule": "accuracy_tolerance",
        "tolerance_pp": tolerance,
        "region": r,
        "lam_region": [float(row["lam_lo"]), float(row["lam_hi"])],
        "train": {"acc": float(row["acc"]), "co2_g": float(row["co2_g"]),
                  "energy_kwh": float(row["energy_kwh"]), "mean_budget": float(row["mean_budget"])},
        "vs_peak": {"acc_pp": float(row["acc"] - peak["acc"]) * 100,
                    "co2_pct": float(row["co2_g"] / peak["co2_g"] - 1) * 100},
    }
