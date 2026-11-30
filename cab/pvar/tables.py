"""Result tables of the comparison: fronts, operating points and edges."""
import numpy as np
import pandas as pd

from cab.peval import bootstrap, measures

# what an input adds: name of the edge, variant without the input, variant with it
EDGES = [("+level (CI-blind)", "fixed budget", "difficulty-only"),
         ("+level (CI-aware)", "carbon-only", "full system"),
         ("+CI (level-blind)", "fixed budget", "carbon-only"),
         ("+CI (level-aware)", "difficulty-only", "full system")]


def all_fronts(results):
    """The fronts of all variants stacked, with values on the training and test questions per policy."""
    front = pd.concat([v["front"].assign(variante=name) for name, v in results.items()], ignore_index=True)
    return front[["variante"] + [c for c in front.columns if c != "variante"]]


def variant_points(results, test, weights, samples, budgets, levels):
    """Operating points of all variants on the test questions; plus, per point, the correctness per question for the edges."""
    rows = []
    correct = {}
    for name, v in results.items():
        for p in v["points"]:
            r = p["region"]
            row = {"variante": name, "punkt": p["punkt"], "tau": p["tau"], "erreicht": r is not None, "region": r}
            if r is not None:
                f = v["front"].iloc[r]
                c = measures.policy_correct(v["matrices"][r], test["grid"], v["year"])
                acc, lo, hi = bootstrap.interval(c, weights, samples)
                row.update(train_acc=f["train_acc"], test_acc=acc, acc_lo=lo, acc_hi=hi, co2_mg=f["test_co2_mg"],
                           energy_j=f["test_energy_j"], think_tokens=f["test_think_tokens"],
                           budgets=describe(np.array(budgets)[v["matrices"][r]], levels))
                correct[(name, p["punkt"])] = c
            rows.append(row)
    points = pd.DataFrame(rows)
    points["region"] = points["region"].astype("Int64")
    return points, correct


def edges_table(points, correct, weights, samples):
    """Per edge and operating point: paired difference of the accuracy (to − from) and change of the CO₂."""
    values = points.set_index(["variante", "punkt"])
    rows = []
    for edge, start, end in EDGES:
        for label in points["punkt"].unique():
            row = {"kante": edge, "punkt": label, "von": start, "nach": end}
            a, b = (start, label), (end, label)
            row["erreicht"] = a in correct and b in correct
            if row["erreicht"]:
                diff, lo, hi = bootstrap.difference(correct[b], correct[a], weights, samples)
                row.update(diff_train_pp=(values.loc[b, "train_acc"] - values.loc[a, "train_acc"]) * 100,
                           diff_acc_pp=diff * 100, diff_acc_lo=lo * 100, diff_acc_hi=hi * 100,
                           co2_pct=(values.loc[b, "co2_mg"] / values.loc[a, "co2_mg"] - 1) * 100)
            rows.append(row)
    return pd.DataFrame(rows)


def describe(table, levels):
    """Budget table level × bucket in short form, depending on what it depends on."""
    if (table == table[0, 0]).all():
        return str(table[0, 0])
    if (table == table[:, :1]).all():
        return " ".join(f"d{d}:{b}" for d, b in zip(levels, table[:, 0]))
    if (table == table[:1, :]).all():
        return " ".join(f"k{k}:{b}" for k, b in enumerate(table[0]))
    return "je Zelle"


def print_comparison(points, edges, reference):
    point_columns = ["variante", "punkt", "erreicht", "region", "train_acc", "test_acc", "acc_lo", "acc_hi",
                     "co2_mg", "energy_j", "think_tokens"]
    edge_columns = ["kante", "punkt", "erreicht", "diff_train_pp", "diff_acc_pp", "diff_acc_lo", "diff_acc_hi",
                    "co2_pct"]
    digits = {"train_acc": 4, "test_acc": 3, "acc_lo": 3, "acc_hi": 3, "co2_mg": 3, "energy_j": 1, "think_tokens": 0}
    shown = points[point_columns].round(digits)
    shown["region"] = [str(r) if ok else "–" for r, ok in zip(shown["region"], shown["erreicht"])]
    print(f"Ablesepunkte: der eigene genaueste Punkt (peak) und je τ die sparsamste Policy mit "
          f"Train-Genauigkeit ≥ {reference:.4f} − τ (genauester Punkt des vollen Systems); "
          f"Test-Genauigkeit mit 95-%-Intervall, CO₂ in mg CO₂eq, Energie in J:")
    print(shown.to_string(index=False, na_rep="–"))

    print("\nGewählte Budgets (d = Stufe, k = CI-Bucket, k0 = sauberster; die Tabellen des vollen Systems "
          "zeigt evaluation/):")
    for p in points[points["erreicht"]].itertuples():
        print(f"  {p.variante:<16} {p.punkt:<6} {p.budgets}")

    shown = edges[edge_columns].round(1)
    numbers = shown.select_dtypes("number").columns
    shown[numbers] = shown[numbers] + 0.0       # show −0.0 from rounding residue as 0.0
    print("\nKanten – was ein Eingang bringt (nach − von; Genauigkeit gepaart, 95 %, in pp; CO₂ relativ in %):")
    print(shown.to_string(index=False, na_rep="–"))
