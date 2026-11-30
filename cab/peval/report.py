"""Result tables: the front on the test questions, the operating points and the reference points."""
import numpy as np
import pandas as pd

from . import bootstrap, measures

J_PER_KWH = 3.6e6


def front_table(path, matrices, means, means_window, weights, year):
    """Per policy the values on the training questions (from path.csv) and on the test questions in the evaluation year."""
    rows = []
    for r in range(len(path)):
        test = measures.policy_values(matrices[r], means, weights, year)
        row = {"region": r, "lam_lo": path["lam_lo"][r], "lam_hi": path["lam_hi"][r],
               "train_acc": path["acc"][r], "train_co2_mg": path["co2_g"][r] * 1000,
               "train_energy_j": path["energy_kwh"][r] * J_PER_KWH,
               "test_acc": test["acc"], "test_co2_mg": test["co2_g"] * 1000,
               "test_energy_j": test["energy_kwh"] * J_PER_KWH, "test_think_tokens": test["think_tokens"]}
        if means_window is not None:
            window = measures.policy_values(matrices[r], means_window, weights, year)
            row["test_co2_mg_window"] = window["co2_g"] * 1000
            row["test_energy_j_window"] = window["energy_kwh"] * J_PER_KWH
        rows.append(row)
    return pd.DataFrame(rows)


def points_table(artifacts, front, matrices, test, weights, year, factors, budgets):
    """Operating points of the system and the reference points natural, Oracle and every single budget."""
    samples = bootstrap.draws(test["n"])
    natural = test["natural"]
    natural_correct = {d: v["correct"] for d, v in natural.items()}
    peak_correct = measures.policy_correct(matrices[0], test["grid"], year)
    peak_train = front["train_acc"][0]
    rows = []

    for p in artifacts:
        r = p["region"]
        correct = measures.policy_correct(matrices[r], test["grid"], year)
        f = front.iloc[r]
        row = {"punkt": f"System τ={p['tau']:g}", "tau": p["tau"], "region": r, "train_acc": f["train_acc"],
               "train_loss_pp": (peak_train - f["train_acc"]) * 100}
        row.update(accuracy(correct, weights, samples, natural_correct))
        diff, lo, hi = bootstrap.difference(correct, peak_correct, weights, samples)
        row.update(diff_peak_pp=diff * 100, diff_peak_lo=lo * 100, diff_peak_hi=hi * 100,
                   co2_mg=f["test_co2_mg"], energy_j=f["test_energy_j"], think_tokens=f["test_think_tokens"])
        if factors is not None:
            row.update(co2_mg_window=f["test_co2_mg_window"], energy_j_window=f["test_energy_j_window"])
        rows.append(row)

    window_natural = None if factors is None else {d: factors["natural"] for d in natural}
    rows.append(fixed_row("natural", natural, weights, samples, None, year, window_natural))

    best = measures.oracle(test["grid"])
    window_oracle = None if factors is None else {d: factors["budgets"][v["choice"]] for d, v in best.items()}
    rows.append(fixed_row("oracle", best, weights, samples, natural_correct, year, window_oracle))

    for j, b in enumerate(budgets):
        single = measures.column(test["grid"], j)
        window_single = None if factors is None else {d: factors["budgets"][j] for d in single}
        rows.append(fixed_row(f"budget {b}", single, weights, samples, natural_correct, year, window_single))

    points = pd.DataFrame(rows)
    natural_row = points[points["punkt"] == "natural"].iloc[0]
    is_system = points["tau"].notna()
    points["co2_vs_peak_pct"] = np.where(is_system, (points["co2_mg"] / points["co2_mg"][0] - 1) * 100, np.nan)
    points["co2_vs_natural_pct"] = (points["co2_mg"] / natural_row["co2_mg"] - 1) * 100
    if factors is not None:
        points["co2_vs_natural_pct_window"] = (points["co2_mg_window"] / natural_row["co2_mg_window"] - 1) * 100
    return points


def accuracy(correct, weights, samples, natural_correct):
    acc, lo, hi = bootstrap.interval(correct, weights, samples)
    row = {"test_acc": acc, "acc_lo": lo, "acc_hi": hi}
    if natural_correct is not None:
        diff, lo, hi = bootstrap.difference(correct, natural_correct, weights, samples)
        row.update(diff_natural_pp=diff * 100, diff_natural_lo=lo * 100, diff_natural_hi=hi * 100)
    return row


def fixed_row(name, per_question, weights, samples, natural_correct, year, window_factor):
    """Reference point without reference to the CI: CO₂ with the annual mean CI of the evaluation year."""
    correct = {d: v["correct"] for d, v in per_question.items()}
    values = measures.fixed_values(per_question, weights, year["ci_mean"])
    row = {"punkt": name}
    row.update(accuracy(correct, weights, samples, natural_correct))
    row.update(co2_mg=values["co2_g"] * 1000, energy_j=values["energy_kwh"] * J_PER_KWH,
               think_tokens=values["think_tokens"])
    if window_factor is not None:
        window = measures.fixed_values(per_question, weights, year["ci_mean"], window_factor)
        row.update(co2_mg_window=window["co2_g"] * 1000, energy_j_window=window["energy_kwh"] * J_PER_KWH)
    return row


def print_points(points):
    """Two blocks: accuracy with intervals, then CO₂ and energy."""
    accuracy_columns = ["punkt", "train_loss_pp", "test_acc", "acc_lo", "acc_hi", "diff_peak_pp", "diff_peak_lo",
                        "diff_peak_hi", "diff_natural_pp", "diff_natural_lo", "diff_natural_hi"]
    cost_columns = ["punkt", "co2_mg", "co2_vs_peak_pct", "co2_vs_natural_pct", "energy_j", "think_tokens",
                    "co2_mg_window", "co2_vs_natural_pct_window", "energy_j_window"]
    digits = {c: 1 for c in points.columns if c != "punkt"}
    digits.update(train_loss_pp=2, test_acc=3, acc_lo=3, acc_hi=3, co2_mg=3, co2_mg_window=3, think_tokens=0)
    shown = points.round(digits)
    print("Genauigkeit auf Test (Intervalle: 95 %, Bootstrap über die Testfragen, gepaart; Differenzen in pp):")
    print(shown[accuracy_columns].to_string(index=False, na_rep="–"))
    print("\nKosten je Anfrage auf Test im Bewertungsjahr (CO₂ in mg CO₂eq, Energie in J; "
          "_window = hochgerechnet auf die gemessene Fensterenergie):")
    print(shown[[c for c in cost_columns if c in shown.columns]].to_string(index=False, na_rep="–"))


def print_tables(artifacts, matrices, levels, budgets):
    for p in artifacts:
        m = np.array(budgets)[matrices[p["region"]]]
        table = pd.DataFrame(m, index=pd.Index(levels, name="Stufe"), columns=[f"k{k}" for k in range(m.shape[1])])
        print(f"\nτ = {p['tau']:g} pp ({p['file']}) – Budget je Stufe (Zeile) und CI-Bucket (Spalte, k0 = sauberster):")
        print(table.to_string())
