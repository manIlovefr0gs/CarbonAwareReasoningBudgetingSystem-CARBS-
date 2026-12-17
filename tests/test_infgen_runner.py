"""One model run of the inference generator, from the tokenizer checks to the records – without model and GPU.

Tokenizer, engine and GPU meter are stand-ins (infgen_fakes). Everything in between is the real code:
prompts, thinking and answer phase, measurement windows, judgment, records and meta.json.
"""
import asyncio
import json
from dataclasses import replace

import pytest

pytest.importorskip("pynvml")       # cab.infgen.energy reads the GPU counters through it

from cab.infgen import cli, data, diagnose, runner, store                        # noqa: E402
from cab.infgen import engine as engine_module                                   # noqa: E402
from cab.infgen.config import load_config                                        # noqa: E402
from cab.infgen.forcing import GenParams, GenResult, derive_seed                 # noqa: E402
from infgen_fakes import EOS, THINK_END, WAIT, FakeEngine, FakeMeter, FakeTokenizer, write_config  # noqa: E402

# the scripted model always answers 4, so the last question is answered wrongly
ITEMS = [data.Item(f"toy-{i}", "toy", i, 0, "train", f"What is {4 - i}+{i}?", gold)
         for i, gold in enumerate(["4", "4", "4", "5"])]


@pytest.fixture
def setup(tmp_path, monkeypatch, generation_config):
    """Config, stand-in engine and a function that runs the one model of the config."""
    def build(**config):
        cfg = load_config(write_config(tmp_path / "c.toml", output_dir=tmp_path / "runs", **config))
        tok = FakeTokenizer()
        engine = FakeEngine(tok)
        monkeypatch.setattr(engine_module, "load_tokenizer", lambda model: tok)
        monkeypatch.setattr(engine_module, "VLLMEngine", lambda cfg, model: engine)

        def run_model():
            asyncio.run(runner.run_model(cfg, cfg.models[0], ITEMS, "hash-of-items", FakeMeter()))

        return cfg, engine, run_model
    return build


def test_natural_run_writes_records_meta_and_windows(setup):
    cfg, engine, run_model = setup()
    run_model()
    model_dir = cfg.output_dir / "m-small"

    records = store.read_jsonl(store.run_file(model_dir, "toy", None, cfg.run.seed))
    assert [r["sample_id"] for r in sorted(records, key=lambda r: r["idx"])] == [it.sample_id for it in ITEMS]
    for r in records:
        assert (r["budget"], r["stop_reason"], r["answer_finish"]) == (None, "think_end", "stop")
        assert (r["n_rounds"], r["n_waits"]) == (1, 0)
        assert (r["thinking"], r["answer"], r["guess"]) == ("2+2=4", "4}", "4")
        assert (r["gen_tokens"], r["answer_tokens"]) == (5 + 2, 2)
        assert r["energy_kwh"] > r["energy_thinking_kwh"] > 0
        assert r["correct"] is (r["sample_id"] != "toy-3")
        assert r["seed"] == derive_seed(cfg.run.seed, r["sample_id"], 1)

    meta = json.loads((model_dir / store.META).read_text(encoding="utf-8"))
    assert meta["schema_version"] == 2
    assert {k: meta["model"][k] for k in ("temperature", "top_p", "top_k", "presence_penalty")} == {
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
    assert "temperature" not in meta["config"]["thinking"]
    assert (meta["tokenizer"]["think_end_id"], meta["tokenizer"]["wait_ids"]) == (THINK_END, [WAIT])
    assert meta["tokenizer"]["prompt_example"].endswith("<|user|>What is 4+0?\n<|assistant|><think>\n")
    assert meta["sessions"][0]["finished_utc"] and set(meta["sessions"][0]["idle"]) == {
        "deep", "loaded_start", "loaded_end"}

    windows = store.read_jsonl(model_dir / store.WINDOWS)
    assert [(w["window_id"], w["phase"], w["n_requests"]) for w in windows] == [
        ("natural-w001", "think", 4), ("natural-w001", "answer", 4)]
    assert engine.warmed and engine.closed


def test_thinking_is_sampled_and_the_answer_is_greedy(setup):
    cfg, engine, run_model = setup()
    run_model()
    tok = FakeTokenizer()
    trigger = tok.encode(cfg.answer.trigger)

    thinking = [(prompt, params) for prompt, params in engine.calls if params.temperature > 0]
    answers = [(prompt, params) for prompt, params in engine.calls if params.temperature == 0]
    assert len(thinking) == len(answers) == len(ITEMS)
    seeds = {derive_seed(cfg.run.seed, it.sample_id, 1) for it in ITEMS}
    assert {params.seed for _, params in thinking} == seeds
    for prompt, params in thinking:
        assert tok.decode(prompt).endswith("<|assistant|><think>\n")
        assert params == GenParams(cfg.thinking.natural_cap, (THINK_END, EOS), 1.0, 0.95, params.seed, 20, 1.5)
    for prompt, params in answers:
        assert prompt[-len(trigger) - 6:] == [*tok.encode("2+2=4"), THINK_END, *trigger]
        assert params == GenParams(cfg.answer.max_tokens, (THINK_END, EOS), 0.0, 1.0, None, 0, 0.0)


def test_a_failed_model_check_leaves_no_meta_json_behind(setup):
    """Otherwise the hash in meta.json would reject the corrected configuration."""
    cfg, engine, run_model = setup(chat_template_kwargs="{}")       # thinking not switched on
    with pytest.raises(ValueError, match="schließt die Thinking-Phase selbst"):
        run_model()
    assert not (cfg.output_dir / "m-small").exists()
    assert engine.calls == []

    cfg, engine, run_model = setup()                                # corrected: the same folder is accepted
    run_model()
    assert (cfg.output_dir / "m-small" / store.META).exists()


# ----------------------------------------- one trace per question, all budgets from it ---

SWEEP = {"budgets": "[8, 16]", "thinking_extra": 'forcing = "wait"\nsweep = true'}
THOUGHT = FakeTokenizer().encode("2+2=4")
TRACE = [*THOUGHT, WAIT, *THOUGHT, WAIT, *THOUGHT[:4]]      # what the scripted model writes when forced to 16 tokens


def is_thinking(params) -> bool:
    return params.temperature > 0


def is_answer(params) -> bool:
    return params.temperature == 0 and params.max_tokens > 1        # the self-test asks for single tokens


def records_of(cfg, budget) -> dict:
    path = store.run_file(cfg.output_dir / "m-small", "toy", budget, cfg.run.seed)
    return {r["sample_id"]: r for r in store.read_jsonl(path)}


def test_sweep_thinks_once_per_question_and_answers_at_every_budget(setup):
    cfg, engine, run_model = setup(**SWEEP)
    run_model()
    model_dir = cfg.output_dir / "m-small"
    tok = FakeTokenizer()
    trigger = tok.encode(cfg.answer.trigger)

    # one forced request per question, to the largest budget, with the seed of the question
    forced = [params for _, params in engine.calls if is_thinking(params) and params.wait_id is not None]
    assert sorted(p.seed for p in forced) == sorted(derive_seed(cfg.run.seed, it.sample_id, 1) for it in ITEMS)
    assert all(p == GenParams(16, (THINK_END, EOS), 1.0, 0.95, p.seed, 20, 1.5, WAIT) for p in forced)

    traces = store.read_jsonl(store.trace_file(model_dir, "toy", 16))
    assert sorted(t["sample_id"] for t in traces) == sorted(it.sample_id for it in ITEMS)
    for t in traces:
        assert (t["tokens"], t["stop_reason"], t["budget"], t["n_waits"]) == (TRACE, "budget", 16, 2)
        assert t["thinking"] == tok.decode(TRACE) and t["window_id"] == "b16-w001"
        assert t["seed"] == derive_seed(cfg.run.seed, t["sample_id"], 1)

    # every budget answers from the head of the trace; its records look like those of a run of its own
    answer_prompts = [prompt for prompt, params in engine.calls if is_answer(params)]
    for budget, waits in ((8, 1), (16, 2)):
        head = TRACE[:budget]
        records = records_of(cfg, budget)
        assert sorted(records) == sorted(it.sample_id for it in ITEMS)
        for r in records.values():
            assert (r["budget"], r["stop_reason"], r["answer_finish"]) == (budget, "budget", "stop")
            assert (r["n_rounds"], r["n_waits"]) == (1, waits)
            assert (r["gen_tokens"], r["answer_tokens"]) == (budget + 2, 2)
            assert (r["answer"], r["guess"]) == ("4}", "4") and r["correct"] is (r["sample_id"] != "toy-3")
            assert r["window_id"].startswith(f"b{budget}-w")
            # no thinking phase of this budget was measured, and the trace file holds the text once
            assert (r["energy_kwh"], r["energy_thinking_kwh"], r["thinking"]) == (None, None, None)
        tail = [*head, THINK_END, *trigger]
        assert sum(prompt[-len(tail):] == tail for prompt in answer_prompts) == 4

    natural = records_of(cfg, None)                 # the natural run stays a measured run of its own
    assert len(natural) == 4 and all(r["energy_kwh"] > r["energy_thinking_kwh"] > 0 for r in natural.values())

    windows = store.read_jsonl(model_dir / store.WINDOWS)
    assert [(w["window_id"], w["phase"], w["budget"], w["n_requests"]) for w in windows] == [
        ("b16-w001", "think", 16, 4),               # the traces
        ("b8-w001", "answer", 8, 4), ("b16-w002", "answer", 16, 4),
        ("natural-w001", "think", None, 4), ("natural-w001", "answer", None, 4)]


def test_an_interrupted_sweep_goes_on_without_thinking_again(setup):
    cfg, engine, run_model = setup(**SWEEP)

    def breaks_in_the_answers(prompt, params):
        if is_answer(params):
            raise RuntimeError("run interrupted")
        return engine._default(prompt, params)

    engine.script = breaks_in_the_answers
    with pytest.raises(ExceptionGroup):
        run_model()
    trace_file = store.trace_file(cfg.output_dir / "m-small", "toy", 16)
    stored = trace_file.read_bytes()
    assert len(store.read_jsonl(trace_file)) == 4 and not records_of(cfg, 8)

    engine.script = engine._default
    engine.calls.clear()
    run_model()
    assert [params for _, params in engine.calls if is_thinking(params) and params.wait_id is not None] == []
    assert trace_file.read_bytes() == stored
    assert len(records_of(cfg, 8)) == len(records_of(cfg, 16)) == len(records_of(cfg, None)) == 4


def test_a_finished_sweep_generates_nothing_again_and_a_missing_budget_only_its_answers(setup):
    cfg, engine, run_model = setup(**SWEEP)
    run_model()
    model_dir = cfg.output_dir / "m-small"
    stored = store.trace_file(model_dir, "toy", 16).read_bytes()

    engine.calls.clear()
    run_model()
    assert [params.max_tokens for _, params in engine.calls] == [1, 1]         # only the self-test of the engine

    store.run_file(model_dir, "toy", 8, cfg.run.seed).unlink()
    engine.calls.clear()
    run_model()
    assert [params for _, params in engine.calls if is_thinking(params)] == []
    assert len([params for _, params in engine.calls if is_answer(params)]) == 4
    assert len(records_of(cfg, 8)) == 4 and store.trace_file(model_dir, "toy", 16).read_bytes() == stored
    assert [w["window_id"] for w in store.read_jsonl(model_dir / store.WINDOWS) if w["budget"] == 8] == [
        "b8-w001", "b8-w002"]


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_trace_that_broke_off_is_answered_only_below_the_break(setup, interrupted):
    """… whether the answers follow in the same session or after a restart, from the stored traces."""
    cfg, engine, run_model = setup(**SWEEP)
    tok = FakeTokenizer()

    def breaks_one_trace(prompt, params):
        if params.wait_id is not None and is_thinking(params) and "What is 3+1?" in tok.decode(prompt):
            return GenResult([*TRACE[:10], len(tok), *TRACE[11:]], "length", None)     # an invalid token ID
        if interrupted and is_answer(params):
            raise RuntimeError("run interrupted")
        return engine._default(prompt, params)

    engine.script = breaks_one_trace
    if interrupted:
        with pytest.raises(ExceptionGroup):
            run_model()
        engine.script = engine._default
    run_model()

    (trace,) = [t for t in store.read_jsonl(store.trace_file(cfg.output_dir / "m-small", "toy", 16))
                if t["sample_id"] == "toy-1"]
    assert (trace["tokens"], trace["stop_reason"]) == (TRACE[:10], "invalid_token")
    below, beyond = records_of(cfg, 8)["toy-1"], records_of(cfg, 16)["toy-1"]
    assert (below["stop_reason"], below["answer_finish"], below["correct"]) == ("budget", "stop", True)
    assert (beyond["stop_reason"], beyond["answer_finish"], beyond["correct"]) == ("invalid_token", "skipped", False)
    assert (beyond["gen_tokens"], beyond["answer_tokens"], beyond["guess"]) == (10, 0, "")
    assert all(r["stop_reason"] == "budget" for sid, r in records_of(cfg, 16).items() if sid != "toy-1")


def test_without_sweep_every_budget_is_forced_and_measured_as_a_run_of_its_own(setup):
    """The energy runs: forcing inside one request, but one measured thinking phase per budget."""
    cfg, engine, run_model = setup(budgets="[8, 16]", thinking_extra='forcing = "wait"')
    run_model()
    tok = FakeTokenizer()

    forced = [params.max_tokens for _, params in engine.calls if is_thinking(params) and params.wait_id is not None]
    assert sorted(forced) == [8] * 4 + [16] * 4
    assert not store.trace_file(cfg.output_dir / "m-small", "toy", 16).exists()
    for budget, waits in ((8, 1), (16, 2)):
        for r in records_of(cfg, budget).values():
            assert (r["stop_reason"], r["n_rounds"], r["n_waits"]) == ("budget", 1, waits)
            assert r["thinking"] == tok.decode(TRACE[:budget])
            assert r["energy_kwh"] > r["energy_thinking_kwh"] > 0
    windows = store.read_jsonl(cfg.output_dir / "m-small" / store.WINDOWS)
    assert [(w["window_id"], w["phase"]) for w in windows][:4] == [
        ("b8-w001", "think"), ("b8-w001", "answer"), ("b16-w001", "think"), ("b16-w001", "answer")]


def test_no_window_runs_if_the_engine_does_not_insert_the_wait_token(setup):
    cfg, engine, run_model = setup(**SWEEP)
    engine.script = lambda prompt, params: engine._default(prompt, replace(params, wait_id=None))
    with pytest.raises(RuntimeError, match="Wait-Insertion ist in der Engine nicht aktiv"):
        run_model()
    assert store.read_jsonl(cfg.output_dir / "m-small" / store.WINDOWS) == []
    assert engine.closed


def test_forcing_in_rounds_does_not_ask_the_engine_for_wait_insertion(setup):
    cfg, engine, run_model = setup(budgets="[8]", presence_penalty=0.0)
    run_model()
    assert all(params.wait_id is None for _, params in engine.calls)
    assert all(r["energy_kwh"] > 0 and r["thinking"] for r in records_of(cfg, 8).values())


# ------------------------------------------------------------ diagnosis, command line ---

@pytest.mark.parametrize("natural", [True, False])
def test_diagnose_reads_a_sweep_whose_budgets_carry_no_energy(setup, capsys, natural):
    cfg, engine, run_model = setup(natural=natural, **SWEEP)
    data.sync_items(cfg.output_dir / "items.jsonl", ITEMS)
    run_model()
    diagnose.run(cfg)

    out = capsys.readouterr().out
    assert "Budget-Läufe mit Denk-Token ≠ Budget: 0" in out
    assert "Wait je Aufgabe" in out and "Sweep: die Budgets sind aus einem Trace abgeschnitten" in out
    assert "s_je_Anfrage" in out and "Laufzeit aller Fenster" in out
    table = (cfg.output_dir / "m-small" / "diagnose.csv").read_text(encoding="utf-8").splitlines()
    assert table[0] == "run,level,n,acc,think_tokens,energy_wh"
    assert [row.split(",")[:5] for row in table[1:3]] == [
        ["8", "0", "4", "0.75", "8.0"], ["16", "0", "4", "0.75", "16.0"]]
    assert table[1].endswith(",") and table[2].endswith(",")            # no energy for the budgets …
    assert len(table) == (4 if natural else 3)
    if natural:
        assert table[3].startswith("natural,0,4,0.75,5.0,") and not table[3].endswith(",")      # … only for this run


@pytest.mark.parametrize("flags, folder, budgets, sweep, natural", [
    ([], "runs", [8, 16], True, True),
    (["--energy"], "runs_energy", [8, 16], False, False),
    (["--smoke"], "runs_smoke", [8, 16], True, True),
    (["--energy", "--smoke"], "runs_energy_smoke", [8, 16], False, False),
])
def test_command_line_picks_the_gpu_and_the_variant_of_the_run(setup, monkeypatch, flags, folder, budgets, sweep,
                                                               natural):
    cfg, _, _ = setup(**SWEEP)
    seen = {}
    monkeypatch.setattr(diagnose, "run", lambda cfg, model: seen.update(cfg=cfg, model=model))
    for name in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "VLLM_USE_FLASHINFER_SAMPLER"):
        monkeypatch.setenv(name, "before")              # restored after the test
    cli.main([str(cfg.output_dir.parent / "c.toml"), "--model", "m-small", "--gpu", "1", "--diagnose", *flags])

    got = seen["cfg"]
    assert (got.energy.gpu_indices, seen["model"]) == ([1], "m-small")
    assert got.output_dir == cfg.output_dir.parent / folder
    assert (got.thinking.budgets, got.thinking.sweep, got.thinking.natural) == (budgets, sweep, natural)
    assert got.measurement_hash(got.models[0]) != cfg.measurement_hash(cfg.models[0])      # bound to its GPU
    import os
    assert (os.environ["CUDA_VISIBLE_DEVICES"], os.environ["CUDA_DEVICE_ORDER"]) == ("1", "PCI_BUS_ID")
