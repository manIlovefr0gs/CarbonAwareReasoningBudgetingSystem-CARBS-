"""Tests without GPU and without real data."""
import json

import numpy as np
import pandas as pd
import pytest

from cab.polgen import cli as run
from fixtures import BUDGETS, write_ci_csv, write_generator_output
from cab.polgen import artifact, frontier, policy
from cab.polgen.config import ConfigError, config_hash, load_config


def test_front_and_hull():
    support = pd.DataFrame({"level": 0, "budget": [1, 2, 3, 4, 5], "n": 10, "acc": [0.1, 0.5, 0.55, 0.8, 0.8],
                            "acc_se": 0.1, "energy_kwh": [1.0, 2.0, 3.0, 4.0, 5.0], "think_tokens": 0.0})
    curves, table = frontier.curves(support)
    assert curves[0]["budgets"].tolist() == [1, 2, 4]       # 3 is below the hull, 5 is dominated
    assert np.allclose(curves[0]["rates"], [0.4, 0.15])
    assert table.loc[table.on_front & ~table.on_hull, "budget"].tolist() == [3]
    assert not table.set_index("budget").loc[5, "on_front"]


def random_setup(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(3):
        energy = np.cumsum(rng.uniform(0.5, 2.0, 7))
        acc = np.clip(np.sort(rng.uniform(0, 1, 7)) + rng.normal(0, 0.08, 7), 0, 1)
        for j in range(7):
            rows.append({"level": d, "budget": 100 * (j + 1), "n": 20, "acc": acc[j], "acc_se": 0.1,
                         "energy_kwh": energy[j], "think_tokens": 0.0})
    support = pd.DataFrame(rows)
    curves, _ = frontier.curves(support)
    ci = np.sort(rng.uniform(100, 600, 5))
    shares = rng.dirichlet(np.ones(5))
    weights = policy.level_weights("questions", {0: 10, 1: 20, 2: 30})
    return support, curves, ci, shares, weights


def test_path_equals_brute_force():
    for seed in range(5):
        support, curves, ci, shares, weights = random_setup(seed)
        regions = policy.lambda_path(curves, ci)
        path = policy.path_values(regions, curves, ci, shares, weights)
        switch = path["lam_lo"].to_numpy()[1:]
        lams = [0.0, 3 * switch[-1]] + list(switch) + list(np.sqrt(switch[:-1] * switch[1:]))
        for lam in lams:
            r = int(np.searchsorted(switch, lam, side="right"))      # regions are closed on the left
            acc = co2 = 0.0
            for (d, k), j in regions[r]["table"].items():
                c = curves[d]
                value = c["acc"] - lam * c["energy"] * ci[k]
                assert j == np.flatnonzero(value >= value.max() - 1e-12)[0]    # tie: the cheaper vertex
                sub = support[support.level == d]
                assert value[j] >= (sub.acc - lam * sub.energy_kwh * ci[k]).max() - 1e-9
                acc += weights[d] * shares[k] * c["acc"][j]
                co2 += weights[d] * shares[k] * c["energy"][j] * ci[k]
            assert np.isclose(path["acc"][r], acc) and np.isclose(path["co2_g"][r], co2)


def test_path_monotone_and_ends():
    _, curves, ci, shares, weights = random_setup(7)
    regions = policy.lambda_path(curves, ci)
    path = policy.path_values(regions, curves, ci, shares, weights)
    assert (np.diff(path["acc"]) < 0).all() and (np.diff(path["co2_g"]) < 0).all()
    assert all(j == len(curves[d]["budgets"]) - 1 for (d, k), j in regions[0]["table"].items())
    assert all(j == 0 for j in regions[-1]["table"].values())


def test_select():
    _, curves, ci, shares, weights = random_setup(3)
    path = policy.path_values(policy.lambda_path(curves, ci), curves, ci, shares, weights)
    acc = path["acc"].to_numpy()
    assert policy.select(path, 0) == 0
    r = policy.select(path, 5)
    assert acc[r] >= acc[0] - 0.05 and (r + 1 == len(acc) or acc[r + 1] < acc[0] - 0.05)


def test_level_weights():
    assert policy.level_weights("level", {0: 120, 6: 30}) == {0: 0.5, 6: 0.5}
    assert policy.level_weights("questions", {0: 120, 6: 30}) == {0: 0.8, 6: 0.2}
    n = {d: 10 for d in range(7)}
    assert np.allclose(list(policy.level_weights("middle", n).values()), np.array([1, 2, 3, 4, 3, 2, 1]) / 16)
    assert np.allclose(list(policy.level_weights("easy", n).values()), np.array([7, 6, 5, 4, 3, 2, 1]) / 28)
    assert np.allclose(list(policy.level_weights("hard", n).values()), np.array([1, 2, 3, 4, 5, 6, 7]) / 28)


def write_config(folder, results, csv, name="config.toml", judgment="measured", energy="total",
                 budgets=BUDGETS, tolerance=2, extra=""):
    text = (f'[run]\nresults_dir = "{results.as_posix()}"\noutput_dir = "policies"\nmodels = ["m-small"]\n\n'
            f'[data]\njudgment = "{judgment}"\nenergy = "{energy}"\nbudgets = {budgets}\n{extra}\n'
            f'[carbon]\ncsv = "{csv.as_posix()}"\nmetric = "lca"\nn_buckets = 5\n\n'
            f'[weights]\nlevels = "level"\n\n'
            f'[operating_point]\ntolerance = {tolerance}\nsensitivity = [5]\n')
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_config(tmp_path):
    results, csv = tmp_path / "results", tmp_path / "ci.csv"
    with pytest.raises(ConfigError, match="unbekannte"):
        load_config(write_config(tmp_path, results, csv, extra="spare = 1\n"))
    with pytest.raises(ConfigError, match="judgment"):
        load_config(write_config(tmp_path, results, csv, judgment="last_box"))
    with pytest.raises(ConfigError, match="budgets"):
        load_config(write_config(tmp_path, results, csv, budgets=[512, 128]))
    a = load_config(write_config(tmp_path, results, csv))
    b = load_config(write_config(tmp_path, results, csv, energy="thinking"))
    assert config_hash(a) != config_hash(b)


def test_end_to_end(tmp_path, capsys):
    results = write_generator_output(tmp_path / "results")
    csv = write_ci_csv(tmp_path / "ci.csv")
    cfg_path = write_config(tmp_path, results, csv)
    run.main([str(cfg_path)])
    out = tmp_path / "policies" / "DE" / "m-small" / "level"
    expected = {"policy.json", "peak.json", "sens_5.json", "path.csv", "tables.csv", "frontier.csv"}
    assert {p.name for p in out.iterdir()} == expected
    assert "λ-Pfad" in capsys.readouterr().out

    tables = pd.read_csv(out / "tables.csv")
    path = pd.read_csv(out / "path.csv")
    assert len(tables) == len(path) * 4 * 5
    for name in ("peak.json", "policy.json", "sens_5.json"):
        doc = json.loads((out / name).read_text(encoding="utf-8"))
        r = doc["operating_point"]["region"]
        cells = pd.DataFrame(doc["cells"]).rename(columns={"difficulty": "level", "ci_bucket": "bucket"})
        same = tables[tables.region == r].merge(cells, on=["level", "bucket"], suffixes=("", "_doc"))
        assert len(same) == 20 and (same.budget == same.budget_doc).all()

    peak = json.loads((out / "peak.json").read_text(encoding="utf-8"))
    front = pd.read_csv(out / "frontier.csv")
    for d, t in front.groupby("level"):
        best = t.sort_values(["acc", "energy_kwh"], ascending=[False, True]).budget.iloc[0]
        assert {c["budget"] for c in peak["cells"] if c["difficulty"] == d} == {best}
    doc = json.loads((out / "policy.json").read_text(encoding="utf-8"))
    assert artifact.policy_id(doc["ci_buckets"]["edges"], doc["cells"]) == doc["policy_id"]

    run.main([str(cfg_path)])           # same run: allowed
    with pytest.raises(SystemExit, match="anderen output_dir"):
        run.main([str(write_config(tmp_path, results, csv, tolerance=3))])


def test_country_folder(tmp_path):
    """The country comes from the column "Zone id" of the CI file; every country gets its own folder."""
    results = write_generator_output(tmp_path / "results")
    ci = pd.read_csv(write_ci_csv(tmp_path / "de.csv"))
    ci.assign(**{"Zone Name": "France", "Zone Id": "FR"}).to_csv(tmp_path / "fr.csv", index=False)
    for zone in ("de", "fr"):
        run.main([str(write_config(tmp_path, results, tmp_path / f"{zone}.csv", name=f"{zone}.toml"))])
    for zone in ("DE", "FR"):
        assert (tmp_path / "policies" / zone / "m-small" / "level" / "policy.json").is_file()

    ci.drop(columns="Zone Id").to_csv(tmp_path / "none.csv", index=False)
    ci.assign(**{"Zone Id": "../DE"}).to_csv(tmp_path / "bad.csv", index=False)
    for name in ("none", "bad"):
        with pytest.raises(SystemExit, match="Zone id"):
            run.main([str(write_config(tmp_path, results, tmp_path / f"{name}.csv", name=f"{name}.toml"))])
    assert sorted(p.name for p in (tmp_path / "policies").iterdir()) == ["DE", "FR"]
    assert not (tmp_path / "DE").exists()


def test_first_box_and_thinking(tmp_path):
    results = write_generator_output(tmp_path / "results")
    csv = write_ci_csv(tmp_path / "ci.csv")
    run.main([str(write_config(tmp_path, results, csv, name="meas.toml"))])
    meas = pd.read_csv(tmp_path / "policies" / "DE" / "m-small" / "level" / "frontier.csv")
    (tmp_path / "policies").rename(tmp_path / "policies_meas")
    run.main([str(write_config(tmp_path, results, csv, name="main.toml", judgment="first_box",
                               energy="thinking"))])
    out = tmp_path / "policies" / "DE" / "m-small" / "level"
    main = pd.read_csv(out / "frontier.csv")
    assert np.allclose(main.energy_kwh, meas.energy_kwh * 0.9)
    assert not np.allclose(main.acc, meas.acc)
    doc = json.loads((out / "policy.json").read_text(encoding="utf-8"))
    assert doc["provenance"]["config"]["data"]["judgment"] == "first_box"

    (results / "m-small" / "first_box.jsonl").unlink()
    with pytest.raises(SystemExit, match="first_box.jsonl fehlt"):
        run.main([str(tmp_path / "main.toml")])


def test_online_contract(tmp_path):
    """The online service reads the artifact with cab.infserv.context_loader."""
    from cab.infserv import context_loader
    results = write_generator_output(tmp_path / "results")
    run.main([str(write_config(tmp_path, results, write_ci_csv(tmp_path / "ci.csv")))])
    doc = json.loads((tmp_path / "policies" / "DE" / "m-small" / "level" / "policy.json").read_text(encoding="utf-8"))
    view = context_loader.PolicyView.from_dict(doc)
    budgets = {(c["difficulty"], c["ci_bucket"]): c["budget"] for c in doc["cells"]}
    for ci in [100.0] + doc["ci_buckets"]["representatives"] + [9999.0]:
        k = view.buckets.assign(ci)
        loader = context_loader.ContextLoader(view, context_loader.ConstantCIProvider(ci))
        for d in doc["difficulty_contract"]["levels_present"]:
            assert loader.budget_for(d, ci) == budgets[(d, k)]
