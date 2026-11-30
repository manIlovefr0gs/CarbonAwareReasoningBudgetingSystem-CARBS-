"""Tests without GPU and without real data."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cab.pvar import cli as run
from fixtures import BUDGETS, write_ci_csv, write_generator_output
from cab.peval import inputs
from cab.pvar import tables, variants

MAIN = Path(__file__).resolve().parents[1] / "main.py"


def small_support():
    acc = {0: [0.5, 0.8, 0.85, 0.86], 1: [0.2, 0.5, 0.7, 0.75], 2: [0.0, 0.1, 0.3, 0.5]}
    rows = []
    for d, values in acc.items():
        for j, b in enumerate([128, 512, 2048, 8000]):
            rows.append({"level": d, "budget": b, "acc": values[j], "energy_kwh": b * 1e-6 * (1 + 0.1 * d)})
    return pd.DataFrame(rows)


def test_build():
    weights = {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}
    ci, shares = np.array([100.0, 300.0, 500.0]), np.array([0.3, 0.3, 0.4])
    built = variants.build(small_support(), weights, ci, shares)
    assert list(built) == [name for name, _, _ in variants.VARIANTS]

    for name in ("carbon-only", "fixed budget"):
        assert built[name]["tables"].groupby(["region", "bucket"])["budget"].nunique().max() == 1
    for name in ("difficulty-only", "fixed budget"):
        assert set(built[name]["tables"]["bucket"]) == {0}
    assert np.isclose(built["difficulty-only"]["path"]["acc"][0], built["full system"]["path"]["acc"][0])

    fixed = built["fixed budget"]
    pooled = small_support().groupby("budget")[["acc", "energy_kwh"]].mean()
    for r, row in fixed["path"].iterrows():
        b = fixed["tables"].loc[fixed["tables"]["region"] == r, "budget"].iloc[0]
        assert np.isclose(row["acc"], pooled.loc[b, "acc"])
        assert np.isclose(row["co2_g"], pooled.loc[b, "energy_kwh"] * (shares @ ci))


def test_read_off_and_checks():
    path = pd.DataFrame({"acc": [0.80, 0.79, 0.77, 0.70]})
    chosen = variants.read_off(path, 0.81, [1, 2, 5])
    assert [(p["punkt"], p["region"]) for p in chosen] == [("peak", 0), ("τ=1", 0), ("τ=2", 1), ("τ=5", 2)]
    assert variants.read_off(path, 0.9, [1])[1]["region"] is None

    artifacts = [{"file": "peak.json", "tau": 0, "region": 0}, {"file": "s.json", "tau": 2, "region": 1}]
    run.check_read_off(chosen, artifacts)
    with pytest.raises(inputs.EvalError):
        run.check_read_off(chosen, [{"file": "s.json", "tau": 2, "region": 2}])

    built = variants.build(small_support(), {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}, np.array([200.0]), np.array([1.0]))
    full = built["full system"]
    run.check_rebuild(full, {"tables": full["tables"].copy(), "path": full["path"]})
    changed = full["tables"].copy()
    changed.loc[3, "budget"] = 128 if changed.loc[3, "budget"] != 128 else 512
    with pytest.raises(inputs.EvalError):
        run.check_rebuild(full, {"tables": changed, "path": full["path"]})


def test_describe():
    levels = [0, 1]
    assert tables.describe(np.array([[512, 512], [512, 512]]), levels) == "512"
    assert tables.describe(np.array([[512, 512], [2048, 2048]]), levels) == "d0:512 d1:2048"
    assert tables.describe(np.array([[512, 2048], [512, 2048]]), levels) == "k0:512 k1:2048"
    assert tables.describe(np.array([[512, 2048], [128, 2048]]), levels) == "je Zelle"


def setup(tmp_path):
    """Generator output for made-up data, plus the configs of the evaluation and the variants."""
    write_generator_output(tmp_path / "results")
    write_ci_csv(tmp_path / "ci2024.csv", year=2024)
    write_ci_csv(tmp_path / "ci2025.csv", year=2025)
    (tmp_path / "pruefung").mkdir()
    runs = [str(b) for b in BUDGETS] + ["natural"]
    pd.DataFrame({"fenster": 1, "faktor_think": [1.05, 1.03, 1.02, 1.01, 1.2], "faktor_answer": 1.0,
                  "faktor_gesamt": [1.04, 1.03, 1.02, 1.01, 1.15]}, index=runs).to_csv(
        tmp_path / "pruefung" / "m-small_energieabgleich.csv")
    gen = (f'[run]\nresults_dir = "results"\noutput_dir = "policies"\nmodels = ["m-small"]\n\n'
           f'[data]\njudgment = "first_box"\nenergy = "thinking"\nbudgets = {BUDGETS}\n\n'
           f'[carbon]\ncsv = "ci2024.csv"\nmetric = "lca"\nn_buckets = 5\n\n'
           f'[weights]\nlevels = "level"\n\n[operating_point]\ntolerance = 2\nsensitivity = [1, 5]\n')
    (tmp_path / "gen.toml").write_text(gen, encoding="utf-8")
    for name in ("eval", "var"):
        cfg = (f'[run]\nresults_dir = "results"\npolicies_dir = "policies/DE"\noutput_dir = "out_{name}"\n'
               f'models = ["m-small"]\nweights = "level"\n\n[carbon]\ncsv = "ci2025.csv"\n\n[energy]\nwindow_factors = "pruefung"\n')
        (tmp_path / f"{name}.toml").write_text(cfg, encoding="utf-8")
    # otherwise Windows writes to a pipe with cp1252 and fails on characters such as λ
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for command, config in (("polgen", "gen.toml"), ("eval", "eval.toml")):
        done = subprocess.run([sys.executable, str(MAIN), command, str(tmp_path / config)],
                              capture_output=True, text=True, encoding="utf-8", env=env)
        assert done.returncode == 0, done.stderr


def test_end_to_end(tmp_path, capsys):
    setup(tmp_path)
    run.main([str(tmp_path / "var.toml")])
    out = tmp_path / "out_var" / "m-small" / "level"
    assert {p.name for p in out.iterdir()} == {"variants_front.csv", "variants_points.csv", "variants_edges.csv",
                                               "variants.png"}
    assert "dieselben Policies und Ablesepunkte wie der Generator" in capsys.readouterr().out

    system = pd.read_csv(tmp_path / "out_eval" / "m-small" / "level" / "points.csv")
    points = pd.read_csv(out / "variants_points.csv")
    edges = pd.read_csv(out / "variants_edges.csv")
    front = pd.read_csv(out / "variants_front.csv")
    assert list(front["variante"].unique()) == [name for name, _, _ in variants.VARIANTS]

    full = points[points["variante"] == "full system"]
    taus = system[system["tau"].notna()]
    assert np.allclose(full["test_acc"], taus["test_acc"]) and np.allclose(full["co2_mg"], taus["co2_mg"])
    fixed = points[(points["variante"] == "fixed budget") & points["erreicht"]]
    for _, p in fixed.iterrows():
        single = system[system["punkt"] == f"budget {p['budgets']}"].iloc[0]
        assert np.isclose(p["test_acc"], single["test_acc"]) and np.isclose(p["co2_mg"], single["co2_mg"])

    peak = edges[(edges["kante"] == "+CI (level-aware)") & (edges["punkt"] == "peak")].iloc[0]
    assert abs(peak["diff_acc_pp"]) < 1e-9 and abs(peak["co2_pct"]) < 1e-9
    assert points.loc[~points["erreicht"], "test_acc"].isna().all()


def test_missing_frontier(tmp_path):
    setup(tmp_path)
    (tmp_path / "policies" / "DE" / "m-small" / "level" / "frontier.csv").unlink()
    with pytest.raises(SystemExit, match="frontier.csv fehlt"):
        run.main([str(tmp_path / "var.toml")])


def test_other_zone(tmp_path):
    """Policies from the CI of Germany: with the CI of France, building the variants aborts."""
    setup(tmp_path)
    ci = pd.read_csv(tmp_path / "ci2025.csv")
    ci.assign(**{"Zone Name": "France", "Zone Id": "FR"}).to_csv(tmp_path / "ci2025.csv", index=False)
    with pytest.raises(SystemExit, match="Zone 'France'.*Zone 'Germany'"):
        run.main([str(tmp_path / "var.toml")])
    assert not (tmp_path / "out_var").exists()
