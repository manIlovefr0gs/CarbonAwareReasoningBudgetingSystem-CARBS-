"""Evaluation, research question B: the policies of the generator on the test questions and the CI of the evaluation year.

Usage: python main.py eval <config> [--model NAME]
"""
import argparse
import sys

import numpy as np

from cab.loader import electricity, inference
from cab.peval import inputs, measures, plot, report
from cab.peval.config import ConfigError, check_weights, load_config, output_dir, policy_dir, resolve


def evaluate(cfg, model):
    policies = inputs.read_policies(policy_dir(cfg, model))
    provenance = policies["provenance"]
    settings = provenance["config"]["data"]
    budgets = settings["budgets"]
    column = {b: j for j, b in enumerate(budgets)}
    results_dir = resolve(cfg, cfg["run"]["results_dir"])
    judgment, energy = settings["judgment"], settings["energy"]

    test = inputs.questions(results_dir, model, "test", budgets, judgment, energy, with_natural=True)
    inputs.check_same_data(test["info"], provenance)
    levels = test["levels"]
    n_buckets = len(policies["buckets"]["representatives"])
    matrices = inputs.table_matrices(policies["tables"], levels, n_buckets, column)
    inputs.check_points(policies["points"], matrices, levels, budgets)
    mode = check_weights(cfg, provenance, policy_dir(cfg, model))

    train = inputs.questions(results_dir, model, "train", budgets, judgment, energy, with_natural=False)
    check_against_generator(policies["path"], matrices, measures.level_means(train["grid"]),
                            measures.level_weights(mode, train["n"]), inputs.policy_year(policies["buckets"]))

    year = inputs.evaluation_year(resolve(cfg, cfg["carbon"]["csv"]), provenance["config"]["carbon"]["metric"],
                                  policies["buckets"], provenance["carbon"]["zone"])
    folder = cfg["energy"]["window_factors"]
    factors = inputs.window_factors(resolve(cfg, folder) if folder else None, model, energy, budgets)
    weights = measures.level_weights(mode, test["n"])
    means = measures.level_means(test["grid"])
    means_window = None
    if factors is not None:
        means_window = measures.level_means(test["grid"], factors["budgets"])

    front = report.front_table(policies["path"], matrices, means, means_window, weights, year)
    points = report.points_table(policies["points"], front, matrices, test, weights, year, factors, budgets)

    out = output_dir(cfg, model)
    out.mkdir(parents=True, exist_ok=True)
    front.to_csv(out / "front.csv", index=False)
    points.to_csv(out / "points.csv", index=False)
    plot.front_figure(front, points, f"{model} – judgment: {judgment}, energy: {energy}", out / "front.png")

    series = year["series"]
    print(f"\n==================== {model} (Urteil: {judgment}, Energie: {energy}, Gewichtung: {mode})")
    print(f"Test: {sum(test['n'].values())} Fragen, je Stufe " + ", ".join(f"{d}: {n}" for d, n in test["n"].items())
          + f" | Budgets {budgets[0]}–{budgets[-1]} ({len(budgets)}) | Policies auf der Front: {len(front)}")
    print(f"CI {series.info()['start'][:4]}: {series.n_hours} h, Mittel {year['ci_mean']:.1f} g/kWh | "
          f"Stundenanteil je Bucket (Grenzen aus dem Policy-Jahr): " + " ".join(f"{s:.3f}" for s in year["shares"]))
    print("Abgleich mit dem Policy-Generator (Train, CI des Policy-Jahres): stimmt mit path.csv überein")
    if factors is None:
        print("Fenstersumme: keine Faktoren gefunden – Spalten *_window fehlen")
    report.print_points(points)
    report.print_tables(policies["points"], matrices, levels, budgets)
    print(f"Ergebnisse: {out}")


def check_against_generator(path, matrices, means, weights, year):
    """On the training questions with the CI of the policy year, every policy must give the values from path.csv."""
    for r in range(len(path)):
        v = measures.policy_values(matrices[r], means, weights, year)
        same = (np.isclose(v["acc"], path["acc"][r], rtol=1e-9, atol=1e-12)
                and np.isclose(v["co2_g"], path["co2_g"][r], rtol=1e-9, atol=1e-15)
                and np.isclose(v["energy_kwh"], path["energy_kwh"][r], rtol=1e-9, atol=1e-15))
        if not same:
            raise inputs.EvalError(f"Region {r}: die Auswertung kommt auf Train nicht auf die Werte in path.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluation of the policies (research question B)")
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
        for model in models:
            evaluate(cfg, model)
    except (ConfigError, inputs.EvalError, inference.RecordsError, electricity.CIError) as e:
        sys.exit(f"Abbruch: {e}")
