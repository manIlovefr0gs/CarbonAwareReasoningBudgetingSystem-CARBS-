"""Reader of the generator output: split, runs, judgment, energy, contract check, anomalies."""
import json

import pandas as pd
import pytest

from cab.loader import inference
from fixtures import BUDGETS, write_generator_output


def train_ids(results):
    items = [json.loads(x) for x in (results / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    return {it["sample_id"] for it in items if it["split"] == "train"}


def test_split_and_natural(gen_output):
    train = train_ids(gen_output)
    grid, info, report = inference.load(gen_output, "m-small", "train", BUDGETS)
    assert set(grid.sample_id) == train and len(grid) == len(train) * len(BUDGETS)
    assert report["by_level"] == {0: 16, 1: 16, 2: 16, 3: 10} and report["think_off_budget"] == 0
    test, _, _ = inference.load(gen_output, "m-small", "test", BUDGETS)
    assert not set(test.sample_id) & train
    natural, _, _ = inference.load(gen_output, "m-small", "train", [None])
    assert len(natural) == len(train) and natural.budget.isna().all()
    both, _, _ = inference.load(gen_output, "m-small", "train", BUDGETS + [None])
    assert len(both) == len(grid) + len(natural)
    assert inference.fingerprint(grid) == inference.fingerprint(grid.sample(frac=1, random_state=0))


def test_budgets_come_from_caller(gen_output):
    # a budget that is not in meta.json (like 16000 in meta16k.json) is read anyway
    for path in (gen_output / "m-small").glob("*/WAIT_budget8000.jsonl"):
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        for r in rows:
            r["budget"] = 16000
        (path.parent / "WAIT_budget16000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    grid, _, _ = inference.load(gen_output, "m-small", "train", [128, 16000])
    assert sorted(grid.budget.unique()) == [128, 16000]
    with pytest.raises(inference.RecordsError, match="fehlen"):
        inference.load(gen_output, "m-small", "train", [128, 3000])


def test_first_box_and_thinking_energy(gen_output):
    measured, _, _ = inference.load(gen_output, "m-small", "train", BUDGETS + [None])
    first, _, _ = inference.load(gen_output, "m-small", "train", BUDGETS + [None], judgment="first_box")
    thinking, _, _ = inference.load(gen_output, "m-small", "train", BUDGETS, energy="thinking")

    judgments = {}
    for line in (gen_output / "m-small" / "first_box.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        judgments[(r["sample_id"], r["budget"])] = r["correct"]
    for r in first.itertuples():
        budget = None if pd.isna(r.budget) else int(r.budget)
        assert r.correct == int(judgments[(r.sample_id, budget)])
    assert (first.correct != measured.correct).any()
    assert (first.energy_kwh == measured.energy_kwh).all()

    grid = measured[measured.budget.notna()].reset_index(drop=True)
    assert thinking.energy_kwh.tolist() == pytest.approx((grid.energy_kwh * 0.9).tolist())
    assert inference.fingerprint(first) != inference.fingerprint(measured)

    path = gen_output / "m-small" / "first_box.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    with pytest.raises(inference.RecordsError, match="kein Urteil"):
        inference.load(gen_output, "m-small", "train", BUDGETS + [None], judgment="first_box")
    path.unlink()
    with pytest.raises(inference.RecordsError, match="first_box.jsonl fehlt"):
        inference.load(gen_output, "m-small", "train", BUDGETS, judgment="first_box")


def edit(path, change):
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(change(lines)) + "\n", encoding="utf-8")


def train_line(results):
    path = results / "m-small" / "gsm" / "WAIT_budget512.jsonl"
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if json.loads(line)["sample_id"] == "gsm-0":
            return path, i


def set_field(i, field, value):
    def change(lines):
        r = json.loads(lines[i])
        r[field] = value
        lines[i] = json.dumps(r)
        return lines
    return change


def test_guards(gen_output, tmp_path):
    cases = {
        "model": lambda path, i: edit(path, set_field(i, "model", "org/other")),
        "energy": lambda path, i: edit(path, set_field(i, "energy_kwh", 0.0)),
        "missing": lambda path, i: edit(path, lambda lines: lines[:i] + lines[i + 1:]),
        "duplicate": lambda path, i: edit(path, lambda lines: lines + [lines[i]]),
    }
    for name, damage in cases.items():
        results = tmp_path / name
        write_generator_output(results)
        path, i = train_line(results)
        damage(path, i)
        with pytest.raises(inference.RecordsError):
            inference.load(results, "m-small", "train", BUDGETS)
    edit(gen_output / "items.jsonl", lambda lines: lines[:-1])
    with pytest.raises(inference.RecordsError, match="items_sha256"):
        inference.load(gen_output, "m-small", "train", BUDGETS)


def test_report(gen_output):
    path, i = train_line(gen_output)

    def change(lines):
        r = json.loads(lines[i])
        r.update(stop_reason="round_limit", answer_finish="length", gen_tokens=300)
        lines[i] = json.dumps(r)
        return lines
    edit(path, change)
    edit(gen_output / "m-small" / "windows.jsonl",
         lambda lines: [x.replace('"preemptions": 0', '"preemptions": 2') if '"b2048-w001"' in x else x
                        for x in lines])
    # second window file with the same window_id but another start time: does not count for these records
    other = {"window_id": "b512-w001", "phase": "think", "budget": 512, "t_start_utc": "2026-10-28T08:00:00Z",
             "steady": True, "preemptions": 5}
    (gen_output / "m-small" / "windows16k.jsonl").write_text(json.dumps(other) + "\n", encoding="utf-8")
    _, _, report = inference.load(gen_output, "m-small", "train", BUDGETS)
    assert report["stop_reasons"] == {"round_limit": 1} and report["answer_finish"] == {"length": 1}
    assert report["flagged_windows"] == 1 and report["records_in_flagged_windows"] == 58
