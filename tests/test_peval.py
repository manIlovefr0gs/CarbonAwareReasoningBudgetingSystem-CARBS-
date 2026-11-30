"""Tests without GPU and without real data."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cab.peval import cli as run
from fixtures import BUDGETS, write_ci_csv, write_generator_output
from cab.peval import bootstrap, measures

MAIN = Path(__file__).resolve().parents[1] / "main.py"


def test_policy_values_hour_by_hour():
    rng = np.random.default_rng(1)
    levels, n_buckets, n_budgets = [0, 1, 2], 4, 5
    grid = {}
    for d in levels:
        n = 6 + d
        grid[d] = {"correct": (rng.random((n, n_budgets)) < 0.5).astype(float),
                   "energy": rng.uniform(1, 5, (n, n_budgets)), "tokens": rng.uniform(100, 900, (n, n_budgets))}
    matrix = rng.integers(0, n_budgets, (len(levels), n_buckets))
    hours_bucket = rng.integers(0, n_buckets, 500)
    hours_ci = rng.uniform(50, 600, 500)
    shares = np.bincount(hours_bucket, minlength=n_buckets) / 500
    ci_weight = np.bincount(hours_bucket, weights=hours_ci, minlength=n_buckets) / 500
    weights = measures.level_weights("level", {d: len(grid[d]["correct"]) for d in levels})
    v = measures.policy_values(matrix, measures.level_means(grid), weights, {"shares": shares, "ci_weight": ci_weight})

    acc = co2 = 0.0
    for h in range(500):
        for i, d in enumerate(levels):
            j = matrix[i, hours_bucket[h]]
            acc += weights[d] * grid[d]["correct"][:, j].mean() / 500
            co2 += weights[d] * grid[d]["energy"][:, j].mean() * hours_ci[h] / 500
    assert np.isclose(v["acc"], acc) and np.isclose(v["co2_g"], co2)
    c = measures.policy_correct(matrix, grid, {"shares": shares})
    assert np.isclose(sum(weights[d] * c[d].mean() for d in levels), acc)


def test_bootstrap():
    rng = np.random.default_rng(2)
    values = {0: rng.random(20), 1: rng.random(9)}
    weights = {0: 0.5, 1: 0.5}
    samples = bootstrap.draws({0: 20, 1: 9})
    point, lo, hi = bootstrap.interval(values, weights, samples)
    assert np.isclose(point, 0.5 * values[0].mean() + 0.5 * values[1].mean()) and lo <= point <= hi
    assert bootstrap.difference(values, values, weights, samples) == (0.0, 0.0, 0.0)
    assert bootstrap.interval(values, weights, bootstrap.draws({0: 20, 1: 9})) == (point, lo, hi)


def test_oracle():
    grid = {0: {"correct": np.array([[0, 1, 1], [0, 0, 0], [1, 0, 1]], float),
                "energy": np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3]], float), "tokens": np.zeros((3, 3))}}
    best = measures.oracle(grid)[0]
    assert best["choice"].tolist() == [1, 0, 0]
    assert best["correct"].tolist() == [1, 0, 1] and best["energy"].tolist() == [2, 1, 1]


def write_configs(tmp_path, window=True):
    gen = (f'[run]\nresults_dir = "results"\noutput_dir = "policies"\nmodels = ["m-small"]\n\n'
           f'[data]\njudgment = "first_box"\nenergy = "thinking"\nbudgets = {BUDGETS}\n\n'
           f'[carbon]\ncsv = "ci2024.csv"\nmetric = "lca"\nn_buckets = 5\n\n'
           f'[weights]\nlevels = "level"\n\n[operating_point]\ntolerance = 2\nsensitivity = [1, 5]\n')
    factors = "pruefung" if window else ""
    ev = (f'[run]\nresults_dir = "results"\npolicies_dir = "policies/DE"\noutput_dir = "out"\nmodels = ["m-small"]\nweights = "level"\n\n'
          f'[carbon]\ncsv = "ci2025.csv"\n\n[energy]\nwindow_factors = "{factors}"\n')
    (tmp_path / "gen.toml").write_text(gen, encoding="utf-8")
    (tmp_path / "eval.toml").write_text(ev, encoding="utf-8")


def setup(tmp_path):
    write_generator_output(tmp_path / "results")
    write_ci_csv(tmp_path / "ci2024.csv", year=2024)
    write_ci_csv(tmp_path / "ci2025.csv", year=2025)
    (tmp_path / "pruefung").mkdir()
    runs = [str(b) for b in BUDGETS] + ["natural"]
    pd.DataFrame({"fenster": 1, "faktor_think": [1.05, 1.03, 1.02, 1.01, 1.2], "faktor_answer": 1.0,
                  "faktor_gesamt": [1.04, 1.03, 1.02, 1.01, 1.15]}, index=runs).to_csv(
        tmp_path / "pruefung" / "m-small_energieabgleich.csv")
    write_configs(tmp_path)
    # otherwise Windows writes to a pipe with cp1252 and fails on characters such as λ
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    done = subprocess.run([sys.executable, str(MAIN), "polgen", str(tmp_path / "gen.toml")], capture_output=True,
                          text=True, encoding="utf-8", env=env)
    assert done.returncode == 0, done.stderr


def test_end_to_end(tmp_path, capsys):
    setup(tmp_path)
    run.main([str(tmp_path / "eval.toml")])
    out = tmp_path / "out" / "m-small" / "level"
    assert {p.name for p in out.iterdir()} == {"front.csv", "points.csv", "front.png"}
    assert "stimmt mit path.csv überein" in capsys.readouterr().out

    front = pd.read_csv(out / "front.csv")
    path = pd.read_csv(tmp_path / "policies" / "DE" / "m-small" / "level" / "path.csv")
    assert len(front) == len(path) and np.allclose(front["train_acc"], path["acc"])
    points = pd.read_csv(out / "points.csv")
    names = points["punkt"].tolist()
    assert names[:4] == ["System τ=0", "System τ=1", "System τ=2", "System τ=5"]
    assert names[4:6] == ["natural", "oracle"] and len(names) == 6 + len(BUDGETS)
    for _, p in points[points["tau"].notna()].iterrows():
        f = front.iloc[int(p["region"])]
        assert np.isclose(f["test_acc"], p["test_acc"]) and np.isclose(f["test_co2_mg"], p["co2_mg"])
    natural = points[points["punkt"] == "natural"].iloc[0]
    assert np.isclose(natural["energy_j_window"], natural["energy_j"] * 1.2)
    assert points.loc[0, "diff_peak_pp"] == 0


def test_without_window_factors_and_wrong_data(tmp_path):
    setup(tmp_path)
    write_configs(tmp_path, window=False)
    run.main([str(tmp_path / "eval.toml")])
    points = pd.read_csv(tmp_path / "out" / "m-small" / "level" / "points.csv")
    assert "co2_mg_window" not in points.columns

    meta_path = tmp_path / "results" / "m-small" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["measurement_hash"] = "eine andere Messung"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SystemExit, match="anderen Fragen oder einer anderen Messung"):
        run.main([str(tmp_path / "eval.toml")])


def test_other_zone(tmp_path):
    """Policies from the CI of Germany 2024: Germany 2025 works (see above), France 2025 aborts."""
    setup(tmp_path)
    ci = pd.read_csv(tmp_path / "ci2025.csv")
    ci.assign(**{"Zone Name": "France", "Zone Id": "FR"}).to_csv(tmp_path / "ci2025.csv", index=False)
    with pytest.raises(SystemExit, match="Zone 'France'.*Zone 'Germany'"):
        run.main([str(tmp_path / "eval.toml")])
    assert not (tmp_path / "out").exists()