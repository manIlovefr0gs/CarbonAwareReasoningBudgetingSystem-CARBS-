"""Configuration of the inference generator.

Since schema 2 the sampling of the thinking phase is set per model. configs/infgen/main.toml
still holds the settings of the measurement runs of the thesis, configs/infgen/modelcheck.toml
those for the first run of a new model, configs/infgen/pilot.toml those of the pilot for the
paper runs. The tests need neither GPU nor measurement data.
"""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from cab.infgen.config import ConfigError, energy_runs, load_config, smoke
from infgen_fakes import write_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "infgen"
WAIT = 'forcing = "wait"'                # wait insertion inside one request
SWEEP = WAIT + "\nsweep = true"          # … and all budgets from one trace per question
BUDGETS = [128, 256, 512, 1024, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 16000]

# model, difference of the run from main.toml, measurement_hash from data/results/<model>/meta.json or meta16k.json
RUNS = [
    ("r1-distill-qwen-1.5b", {"engine": {"max_num_seqs": 16}},
     "c5348b515ce537c9623d017c9fb6c6fef167d4595485e9bba7274b5dab4f7560"),
    ("r1-distill-qwen-7b", {"thinking": {"budgets": BUDGETS[:-1]}},
     "1af6fded497730a1464f8eccfe5c0c721ca9306acfe4e0805bc81cbccb838d88"),
    ("r1-distill-qwen-7b", {"thinking": {"budgets": BUDGETS[-1:]}},
     "eea1b071e75938fded308d5900bd4cec4d062b1b6f61773ccc4e4faf494e131d"),
    ("r1-distill-llama-8b", {"thinking": {"budgets": BUDGETS[:-1]}},
     "88c85a2e6959d41fdf07385daf7b6dc15c65c0e77c21cd4a8df73b2189147d99"),
    ("r1-distill-llama-8b", {"thinking": {"budgets": BUDGETS[-1:], "natural": False}},
     "08d37bcf340a5b847a0e4549c6995c27494800abd7a4835e01eb8e4bb048d45e"),
]


def schema1_hash(cfg, model) -> str:
    """measurement_hash as schema 1 formed it: temperature and top_p under [thinking], none in the model,
    and without the settings that did not exist then (forcing always in rounds, no sweep, whole model loaded)."""
    full = cfg.as_dict()
    payload = {k: full[k] for k in ("prompt", "thinking", "answer", "engine", "energy", "split", "datasets")}
    assert (payload["thinking"].pop("forcing"), payload["thinking"].pop("sweep")) == ("rounds", False)
    assert payload["engine"].pop("language_model_only") is False
    payload["thinking"] = payload["thinking"] | {"temperature": model.temperature, "top_p": model.top_p}
    payload |= {"run_seed": cfg.run.seed,
                "model": {"name": model.name, "hf_id": model.hf_id, "revision": model.revision,
                          "chat_template_kwargs": model.chat_template_kwargs}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("model, changes, expected", RUNS)
def test_main_config_still_holds_the_settings_of_the_thesis_runs(model, changes, expected):
    """The thesis runs wrote the hash of their settings to meta.json, in schema 1. Each run differs
    from main.toml only in the values listed above; with them filled in, that hash must come out."""
    cfg = load_config(CONFIGS / "main.toml")
    assert cfg.thinking.budgets == BUDGETS
    for section, values in changes.items():
        cfg = replace(cfg, **{section: replace(getattr(cfg, section), **values)})
    model = {m.name: m for m in cfg.models}[model]
    assert (model.top_k, model.presence_penalty) == (0, 0.0)      # what schema 2 added is switched off
    assert schema1_hash(cfg, model) == expected


@pytest.mark.parametrize("name", ["main.toml", "test.toml"])
def test_thesis_models_keep_their_sampling(name):
    cfg = load_config(CONFIGS / name)
    assert cfg.run.schema_version == 2
    for model in cfg.models:
        assert (model.temperature, model.top_p, model.top_k, model.presence_penalty) == (0.6, 0.95, 0, 0.0)


def test_modelcheck_samples_qwen_as_its_model_card_recommends(tmp_path):
    # as shipped, the revision is a placeholder that has to be replaced by a commit hash before a run
    text = (CONFIGS / "modelcheck.toml").read_text(encoding="utf-8").replace('"TODO"', '"0123abc"')
    cfg = load_config(_write(tmp_path / "modelcheck.toml", text))
    model = {m.name: m for m in cfg.models}["qwen3.5-2b"]
    assert model.hf_id == "Qwen/Qwen3.5-2B"
    assert model.chat_template_kwargs == {"enable_thinking": True}
    assert (model.temperature, model.top_p, model.top_k, model.presence_penalty) == (1.0, 0.95, 20, 1.5)
    assert cfg.runs() == [None]                                   # natural reasoning only


def test_a_placeholder_instead_of_a_revision_is_refused(tmp_path):
    path = write_config(tmp_path / "c.toml")
    _write(path, path.read_text(encoding="utf-8").replace('"abc123"', '"TODO"'))
    with pytest.raises(ConfigError, match=r"TODO.*models\[0\]\.revision"):
        load_config(path)


def test_sampling_is_part_of_the_measurement_hash(tmp_path):
    cfg = load_config(write_config(tmp_path / "c.toml"))
    (model,) = cfg.models
    base = cfg.measurement_hash(model)
    for change in ({"temperature": 0.6}, {"top_p": 0.9}, {"top_k": 0}, {"presence_penalty": 0.0}):
        assert cfg.measurement_hash(replace(model, **change)) != base


@pytest.mark.parametrize("field, value", [
    ("temperature", -0.1), ("temperature", 2.5), ("temperature", "0.6"), ("temperature", True),
    ("top_p", 0.0), ("top_p", 1.5),
    ("top_k", -1), ("top_k", 20.0), ("top_k", True),
    ("presence_penalty", 2.5), ("presence_penalty", -3),
])
def test_sampling_that_vllm_would_refuse_is_rejected(tmp_path, field, value):
    with pytest.raises(ConfigError, match=f"m-small: {field} muss"):
        load_config(write_config(tmp_path / "c.toml", **{field: value}))


def test_a_model_without_sampling_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match=r"models\[0\].*'top_k' and 'presence_penalty'"):
        load_config(write_config(tmp_path / "c.toml", sampling="temperature = 1.0\ntop_p = 0.95"))


def test_sampling_under_thinking_points_to_the_models(tmp_path):
    path = write_config(tmp_path / "c.toml", thinking_extra="temperature = 0.6\ntop_p = 0.95")
    with pytest.raises(ConfigError, match=r"thinking: \['temperature', 'top_p'\].*\[\[models\]\]"):
        load_config(path)


def test_a_config_of_schema_1_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="run.schema_version muss 2 sein"):
        load_config(write_config(tmp_path / "c.toml", schema_version=1))


def test_presence_penalty_and_forcing_in_rounds_exclude_each_other(tmp_path):
    """vLLM counts the penalty per request, and forcing in rounds sends one request per round."""
    with pytest.raises(ConfigError, match="m-small: presence_penalty ≠ 0"):
        load_config(write_config(tmp_path / "c.toml", budgets="[8, 16]"))
    cfg = load_config(write_config(tmp_path / "d.toml", budgets="[8, 16]", presence_penalty=0.0))
    assert cfg.runs() == [8, 16, None]


# ------------------------------------------- forcing in one request, sweep, pilot ---

def test_forcing_in_one_request_goes_together_with_the_presence_penalty(tmp_path):
    cfg = load_config(write_config(tmp_path / "c.toml", budgets="[8, 16]", thinking_extra=WAIT))
    assert (cfg.thinking.forcing, cfg.thinking.sweep, cfg.models[0].presence_penalty) == ("wait", False, 1.5)
    assert cfg.runs() == [8, 16, None]


def test_configs_without_the_new_settings_force_in_rounds_as_before(tmp_path):
    cfg = load_config(write_config(tmp_path / "c.toml", budgets="[8]", presence_penalty=0.0))
    assert (cfg.thinking.forcing, cfg.thinking.sweep, cfg.engine.language_model_only) == ("rounds", False, False)
    for name in ("main.toml", "test.toml"):
        thesis = load_config(CONFIGS / name)
        assert (thesis.thinking.forcing, thesis.thinking.sweep) == ("rounds", False)


@pytest.mark.parametrize("budgets, extra, message", [
    ("[8, 16]", 'forcing = "block"', "thinking.forcing"),               # only rounds and wait exist
    ("[8, 16]", "sweep = true", "thinking.sweep braucht"),              # a sweep cuts traces of forcing = "wait"
    ("[]", SWEEP, "thinking.sweep braucht"),                            # … and needs a budget to cut at
])
def test_forcing_and_sweep_are_checked(tmp_path, budgets, extra, message):
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path / "c.toml", budgets=budgets, thinking_extra=extra, presence_penalty=0.0))


def test_forcing_sweep_and_the_loaded_model_part_are_part_of_the_measurement_hash(tmp_path):
    def measurement_hash(name, extra, **engine):
        cfg = load_config(write_config(tmp_path / name, budgets="[8, 16]", thinking_extra=extra,
                                       presence_penalty=0.0))
        cfg = replace(cfg, engine=replace(cfg.engine, **engine))
        return cfg.measurement_hash(cfg.models[0])

    hashes = [measurement_hash("a.toml", ""), measurement_hash("b.toml", WAIT), measurement_hash("c.toml", SWEEP),
              measurement_hash("d.toml", "", language_model_only=True)]
    assert len(set(hashes)) == 4


@pytest.fixture
def pilot(tmp_path):
    # as shipped, the revisions are placeholders that have to be replaced by commit hashes before a run
    text = (CONFIGS / "pilot.toml").read_text(encoding="utf-8")
    assert text.count('"TODO"') == 3
    return load_config(_write(tmp_path / "pilot.toml", text.replace('"TODO"', '"0123abc"')))


def test_pilot_thinks_once_per_question_and_cuts_every_budget_from_it(pilot):
    th = pilot.thinking
    assert (th.forcing, th.sweep, th.natural) == ("wait", True, True)
    assert th.budgets == [256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000]
    assert th.natural_cap == th.budgets[-1] == 16000
    assert pilot.runs() == [*th.budgets, None]
    assert pilot.engine.max_model_len >= 16000 + 1 + pilot.answer.max_tokens + 500     # room for the prompt
    assert pilot.engine.language_model_only
    assert sum(d.n_items for d in pilot.datasets) == 100
    assert (pilot.run.output_dir, pilot.run.seed) == ("runs/pilot", 42)


def test_pilot_samples_the_qwen_models_as_their_model_cards_recommend(pilot):
    assert [(m.name, m.hf_id) for m in pilot.models] == [
        ("qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B"), ("qwen3.5-2b", "Qwen/Qwen3.5-2B"), ("qwen3.5-4b", "Qwen/Qwen3.5-4B")]
    for model in pilot.models:
        assert model.chat_template_kwargs == {"enable_thinking": True}
        assert (model.temperature, model.top_p, model.top_k, model.presence_penalty) == (1.0, 0.95, 20, 1.5)


def test_smoke_shortens_the_run_but_keeps_engine_models_and_forcing(pilot):
    short = smoke(pilot)
    assert short.run.output_dir == "runs/pilot_smoke"
    assert (short.thinking.budgets, short.thinking.natural_cap) == ([256, 1000], 2000)
    assert (short.thinking.forcing, short.thinking.sweep, short.thinking.natural) == ("wait", True, True)
    assert [d.n_items for d in short.datasets] == [8, 8]
    assert (short.energy.idle_seconds, short.energy.stable_seconds) == (5.0, 0.0)
    assert (short.engine, short.models, short.answer, short.prompt) == (
        pilot.engine, pilot.models, pilot.answer, pilot.prompt)
    assert pilot.run.output_dir == "runs/pilot" and pilot.thinking.natural_cap == 16000     # the original is untouched


@pytest.mark.parametrize("budgets, short_budgets, cap", [
    ("[]", [], 64),                                 # a run without budgets stays without
    ("[8, 16, 32]", [8, 32], 64),                   # the smallest and the largest of the small budgets
    ("[8]", [8], 64),
])
def test_smoke_takes_its_budgets_from_the_small_ones_of_the_config(tmp_path, budgets, short_budgets, cap):
    cfg = load_config(write_config(tmp_path / "c.toml", budgets=budgets, thinking_extra=WAIT))
    short = smoke(cfg)
    assert (short.thinking.budgets, short.thinking.natural_cap) == (short_budgets, cap)
    assert short.run.output_dir.endswith("_smoke")


def test_smoke_of_the_thesis_config_stays_below_its_large_budgets():
    short = smoke(load_config(CONFIGS / "main.toml"))
    assert (short.thinking.budgets, short.thinking.natural_cap) == ([128, 512], 2000)


def test_energy_runs_measure_every_budget_as_a_run_of_its_own(pilot):
    real = energy_runs(pilot)
    assert real.run.output_dir == "runs/pilot_energy"
    assert (real.thinking.forcing, real.thinking.sweep, real.thinking.natural) == ("wait", False, False)
    assert real.runs() == pilot.thinking.budgets
    assert (real.engine, real.models, real.energy, real.datasets) == (
        pilot.engine, pilot.models, pilot.energy, pilot.datasets)
    assert real.measurement_hash(real.models[0]) != pilot.measurement_hash(pilot.models[0])
    assert smoke(real).run.output_dir == "runs/pilot_energy_smoke"


def _write(path, text):
    path.write_text(text, encoding="utf-8")
    return path
