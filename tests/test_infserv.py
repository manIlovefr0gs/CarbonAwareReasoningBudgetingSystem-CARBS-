"""Online service without GPU and without a model: CI source, policy lookup and the flow of one request.

The model is replaced by a fake. So the tests do not check what a model answers, but that
the service picks the budget of the policy for every request, keeps to it and writes a record.
"""
import json

import pandas as pd
import pytest

from cab.infserv import cli
from cab.infserv.context_loader import HistoricalCIProvider, PolicyView
from cab.loader import electricity
from cab.polgen import cli as polgen
from fixtures import BUDGETS, write_ci_csv, write_generator_output


class FakeBackend:
    """Implements the GenerationBackend protocol. A round returns at most 2000 tokens and then ends
    with a stop token, like a model that wants to stop before the budget."""

    model_name = "fake/model"
    eos_id = 1
    think_end_id = 2

    def encode_request(self, question, system_text):
        return [10, 11, 12]

    def encode_text(self, text):
        return [20, 21]

    def decode(self, ids, skip_special=True):
        return "42}"

    def generate(self, token_ids, max_new_tokens, stop_ids):
        if max_new_tokens > 2000:
            return [7] * 2000, True, 2001
        return [7] * max_new_tokens, False, max_new_tokens

    def set_seed(self, seed):
        pass


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Made-up measurement data, a CI series for 2024 and a policy built from it; model and GPU are replaced."""
    results = write_generator_output(tmp_path / "results")
    csv = write_ci_csv(tmp_path / "ci2024.csv", year=2024)
    config = tmp_path / "gen.toml"
    config.write_text(
        f'[run]\nresults_dir = "results"\noutput_dir = "policies"\nmodels = ["m-small"]\n\n'
        f'[data]\njudgment = "measured"\nenergy = "total"\nbudgets = {BUDGETS}\n\n'
        f'[carbon]\ncsv = "ci2024.csv"\nmetric = "direct"\nn_buckets = 5\n\n'
        f'[weights]\nlevels = "level"\n\n[operating_point]\ntolerance = 5\nsensitivity = [10]\n', encoding="utf-8")
    polgen.main([str(config)])
    monkeypatch.setattr(cli.HFBackend, "from_pretrained", classmethod(lambda cls, name, **kwargs: FakeBackend()))
    monkeypatch.setattr(cli.NVMLProvider, "create", classmethod(lambda cls, *args, **kwargs: None))
    policy = tmp_path / "policies" / "DE" / "m-small" / "level" / "policy.json"
    return {"results": results, "csv": csv, "policy": policy, "out": tmp_path / "online" / "run.jsonl"}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_historical_provider_projects_the_year(tmp_path):
    series = electricity.load_series(write_ci_csv(tmp_path / "ci.csv", year=2024), "direct")
    provider = HistoricalCIProvider(series, project_year=2024)
    assert provider.at("2026-03-01T10:30:00Z") == electricity.lookup(series, "2024-03-01T10:30:00Z")
    now = pd.Timestamp.now(tz="UTC")
    assert provider.current() == electricity.lookup(series, now, project_year=2024)
    with pytest.raises(electricity.CIError):
        HistoricalCIProvider(series).at("2026-03-01T10:30:00Z")      # outside the series without projection


def test_replay_uses_the_budget_of_the_policy(setup):
    """Questions from items.jsonl, CI from the series: every record carries the budget of its cell and keeps to it."""
    cli.main(["--results-dir", str(setup["results"]), "--policy", str(setup["policy"]), "--out", str(setup["out"]),
              "--ci-source", "historical", "--ci-csv", str(setup["csv"]), "--ci-year", "2024", "--limit", "5"])
    rows = read_rows(setup["out"])
    assert len(rows) == 5

    doc = json.loads(setup["policy"].read_text(encoding="utf-8"))
    view = PolicyView.from_dict(doc)
    assert view.buckets.metric == "direct"
    for row in rows:
        bucket = view.buckets.assign(row["ci_gco2_kwh"])
        assert row["ci_bucket"] == bucket
        assert row["budget"] == view.cells[(row["difficulty"], bucket)]
        assert row["budget_tokens"] == row["budget"] and not row["hit_round_limit"]
        assert row["gen_tokens"] == row["budget"] + row["answer_tokens"]
        assert row["model"] == "fake/model" and row["guess"] == "42"

    cli.main(["--results-dir", str(setup["results"]), "--policy", str(setup["policy"]), "--out", str(setup["out"]),
              "--ci-source", "historical", "--ci-csv", str(setup["csv"]), "--ci-year", "2024", "--limit", "5"])
    assert len(read_rows(setup["out"])) == 5        # second call: questions already answered are skipped


def test_single_question_and_metric_guard(setup):
    """One question passed directly with a fixed CI; a CI metric that does not match the policy aborts."""
    doc = json.loads(setup["policy"].read_text(encoding="utf-8"))
    view = PolicyView.from_dict(doc)
    ci = doc["ci_buckets"]["representatives"][-1]       # dirtiest bucket
    cli.main(["--policy", str(setup["policy"]), "--out", str(setup["out"]), "--ci-source", "constant",
              "--constant-ci", str(ci), "--question", "Was ist 6 mal 7?", "--difficulty", "3", "--gold", "42"])
    (row,) = read_rows(setup["out"])
    assert row["budget"] == view.cells[(3, view.buckets.n_buckets - 1)]
    assert row["correct"] is True and row["question"] == "Was ist 6 mal 7?"

    with pytest.raises(SystemExit, match="passt nicht zur Policy"):
        cli.main(["--policy", str(setup["policy"]), "--out", str(setup["out"]), "--ci-source", "constant",
                  "--ci-metric", "lca", "--question", "x", "--difficulty", "0"])
