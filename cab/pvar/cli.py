"""Variants (research question B): fixed budget, difficulty-only and carbon-only next to the full system.

Builds the variants with the functions of the policy generator from its output and evaluates them with the
functions of the evaluation (cab/peval) on the test questions and the CI of the evaluation year. The evaluation
of the full system itself stays in cab/peval (command eval); here it is only the reference for the comparison.

Usage: python main.py variants <config> [--model NAME]
"""
import argparse
import sys

import numpy as np
import pandas as pd

from cab.loader import electricity, inference
from cab.peval import bootstrap, inputs, measures, report
from cab.peval.config import ConfigError, check_weights, load_config, output_dir, policy_dir, resolve
from cab.pvar import figure, tables, variants


def compare(cfg, model):
    model_dir = policy_dir(cfg, model)
    policies = inputs.read_policies(model_dir)
    provenance = policies["provenance"]
    settings = provenance["config"]["data"]
    budgets = settings["budgets"]
    judgment, energy = settings["judgment"], settings["energy"]
    mode = check_weights(cfg, provenance, model_dir)

    buckets = policies["buckets"]
    ci = np.array(buckets["representatives"])
    shares = np.array(buckets["counts"]) / sum(buckets["counts"])
    train_n = {int(d): n for d, n in provenance["data"]["questions_by_level"].items()}
    built = variants.build(read_support(model_dir), measures.level_weights(mode, train_n), ci, shares)
    check_rebuild(built["full system"], policies)
    reference = policies["path"]["acc"][0]
    taus = sorted(p["tau"] for p in policies["points"] if p["tau"] > 0)
    check_read_off(variants.read_off(policies["path"], reference, taus), policies["points"])

    results_dir = resolve(cfg, cfg["run"]["results_dir"])
    test = inputs.questions(results_dir, model, "test", budgets, judgment, energy, with_natural=True)
    inputs.check_same_data(test["info"], provenance)
    year = inputs.evaluation_year(resolve(cfg, cfg["carbon"]["csv"]), provenance["config"]["carbon"]["metric"],
                                  buckets, provenance["carbon"]["zone"])
    folder = cfg["energy"]["window_factors"]
    factors = inputs.window_factors(resolve(cfg, folder) if folder else None, model, energy, budgets)
    weights = measures.level_weights(mode, test["n"])
    means = measures.level_means(test["grid"])
    means_window = None
    if factors is not None:
        means_window = measures.level_means(test["grid"], factors["budgets"])

    column = {b: j for j, b in enumerate(budgets)}
    results = {}
    for name, v in built.items():
        n_buckets = len(ci) if v["sees_ci"] else 1
        matrices = inputs.table_matrices(v["tables"], test["levels"], n_buckets, column)
        test_year = year if v["sees_ci"] else variants.one_bucket(year)
        results[name] = {"matrices": matrices, "year": test_year,
                         "points": variants.read_off(v["path"], reference, taus),
                         "front": report.front_table(v["path"], matrices, means, means_window, weights, test_year)}

    samples = bootstrap.draws(test["n"])
    points, correct = tables.variant_points(results, test, weights, samples, budgets, test["levels"])
    edges = tables.edges_table(points, correct, weights, samples)
    full = results["full system"]
    references = report.points_table(policies["points"], full["front"], full["matrices"], test, weights, year,
                                     factors, budgets)

    out = output_dir(cfg, model)
    out.mkdir(parents=True, exist_ok=True)
    tables.all_fronts(results).to_csv(out / "variants_front.csv", index=False)
    points.to_csv(out / "variants_points.csv", index=False)
    edges.to_csv(out / "variants_edges.csv", index=False)
    figure.variants_figure(results, points, references,
                           f"{model} – variants, judgment: {judgment}, energy: {energy}", out / "variants.png")

    print(f"\n==================== {model} (Urteil: {judgment}, Energie: {energy})")
    print(f"Test: {sum(test['n'].values())} Fragen | Policies je Variante: "
          + ", ".join(f"{name} {len(v['front'])}" for name, v in results.items()))
    print("Abgleich: Der Bau hier ergibt für das volle System dieselben Policies und Ablesepunkte wie der Generator")
    note = "" if factors is not None else " (ohne Fenstersumme: keine Faktoren gefunden)"
    print(f"Bezugspunkte natural, Oracle und einzelne Budgets wie in evaluation/{note}")
    tables.print_comparison(points, edges, reference)
    print(f"Ergebnisse: {out}")


def read_support(model_dir):
    """The support points of the generator from frontier.csv.

    round_trip reads the numbers back bit for bit; the faster default parser differs in the last
    digit, and the policies would then no longer be guaranteed to be the same as in the generator.
    """
    path = model_dir / "frontier.csv"
    if not path.exists():
        raise inputs.EvalError(f"{path} fehlt – keine vollständige Ausgabe des Policy-Generators")
    return pd.read_csv(path, float_precision="round_trip")


def check_rebuild(full, policies):
    """Building the variants must give the same policies for the full system as the generator."""
    columns = ["region", "level", "bucket", "budget"]
    built, generated = full["tables"][columns].to_numpy(), policies["tables"][columns].to_numpy()
    same = built.shape == generated.shape and (built == generated).all()
    for name in ("acc", "co2_g", "energy_kwh"):
        same = same and np.allclose(full["path"][name], policies["path"][name], rtol=1e-12, atol=0)
    if not same:
        raise inputs.EvalError("der Bau der Varianten ergibt für das volle System andere Policies als der Generator")


def check_read_off(chosen, artifacts):
    """The read-off rule of the variants must hit the regions of the artifacts for the full system."""
    region = {0: 0}
    region.update({p["tau"]: p["region"] for p in chosen if p["tau"] is not None})
    for p in artifacts:
        if region.get(p["tau"]) != p["region"]:
            raise inputs.EvalError(f"{p['file']}: die Ableseregel der Varianten trifft eine andere Region")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Variants (research question B)")
    parser.add_argument("config", help="path to the config file (same layout as for eval)")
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
            compare(cfg, model)
    except (ConfigError, inputs.EvalError, inference.RecordsError, electricity.CIError) as e:
        sys.exit(f"Abbruch: {e}")
