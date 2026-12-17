"""Thinking and answer phase against a scripted engine, and the checks on tokenizer and chat template.

What is tested: which sampling settings reach the engine in which phase, how a budget is forced
(in rounds, or inside one request by the engine), and that a model whose tokenizer or chat template
does not fit is refused before anything is generated.
"""
import asyncio
from array import array
from dataclasses import replace

import pytest

from cab.infgen.config import load_config
from cab.infgen.engine import check_thinking_open, prompt_ids, prompt_text, sampling_kwargs, token_spec
from cab.infgen.forcing import GenParams, GenResult, Thinking, answer, check_wait, cut, think
from infgen_fakes import EOS, SPECIALS, THINK_END, WAIT, FakeEngine, FakeTokenizer, write_config

QUESTION = "What is 2+2?"


@pytest.fixture
def cfg(tmp_path):
    return load_config(write_config(tmp_path / "c.toml"))


@pytest.fixture
def model(cfg):
    return cfg.models[0]


@pytest.fixture
def tk(cfg, model, generation_config):
    return token_spec(FakeTokenizer(), cfg, model)


def run(coroutine):
    return asyncio.run(coroutine)


# ------------------------------------------------------------- sampling per phase ---

def test_natural_thinking_is_sampled_as_the_model_is_configured(cfg, model, tk):
    engine = FakeEngine(FakeTokenizer())
    thinking = run(think(engine, [50, 51], None, tk, cfg.thinking, model, lambda r: 100 + r, lambda n: None))

    ((prompt, params),) = engine.calls
    assert prompt == [50, 51]
    assert params == GenParams(max_tokens=cfg.thinking.natural_cap, stop_ids=(THINK_END, EOS),
                               temperature=1.0, top_p=0.95, seed=101, top_k=20, presence_penalty=1.5)
    assert thinking.tokens == FakeTokenizer().encode("2+2=4")
    assert (thinking.n_rounds, thinking.n_waits, thinking.stop_reason) == (1, 0, "think_end")


def test_forcing_in_rounds_samples_every_round_as_the_model_is_configured(tmp_path, tk):
    cfg = load_config(write_config(tmp_path / "rounds.toml", budgets="[8]", top_k=5, presence_penalty=0.0))
    (model,) = cfg.models

    def script(prompt_ids, params):
        if len(prompt_ids) == 2:                    # first round: the model stops after three tokens
            return GenResult([60, 61, 62], "stop", THINK_END)
        return GenResult([70 + i for i in range(params.max_tokens)], "length", None)

    engine = FakeEngine(FakeTokenizer(), script=script)
    thinking = run(think(engine, [50, 51], 8, tk, cfg.thinking, model, lambda r: 100 + r, lambda n: None))

    assert thinking.tokens == [60, 61, 62, WAIT, 70, 71, 72, 73]       # exactly the budget
    assert (thinking.n_rounds, thinking.n_waits, thinking.stop_reason) == (2, 1, "budget")
    (first_prompt, first), (second_prompt, second) = engine.calls
    assert first_prompt == [50, 51] and second_prompt == [50, 51, 60, 61, 62, WAIT]
    assert first == GenParams(8, (THINK_END, EOS), 1.0, 0.95, 101, 5, 0.0)
    assert second == GenParams(4, (THINK_END, EOS), 1.0, 0.95, 102, 5, 0.0)


# ------------------------------------------ forcing inside one request ("wait") ---

@pytest.fixture
def wait_cfg(tmp_path):
    return load_config(write_config(tmp_path / "wait.toml", budgets="[8, 16]", thinking_extra='forcing = "wait"'))


def forced(engine, budget, tk, cfg) -> Thinking:
    return run(think(engine, [50, 51], budget, tk, cfg.thinking, cfg.models[0], lambda r: 100 + r, lambda n: None))


def test_forcing_in_one_request_leaves_the_wait_insertion_to_the_engine(wait_cfg, tk):
    tok = FakeTokenizer()
    engine = FakeEngine(tok)                        # wants to stop after "2+2=4", every time
    thinking = forced(engine, 8, tk, wait_cfg)

    ((prompt, params),) = engine.calls              # one request, whatever the number of insertions
    assert prompt == [50, 51]
    assert params == GenParams(max_tokens=8, stop_ids=(THINK_END, EOS), temperature=1.0, top_p=0.95, seed=101,
                               top_k=20, presence_penalty=1.5, wait_id=WAIT)
    assert thinking.tokens == [*tok.encode("2+2=4"), WAIT, *tok.encode("2+")]      # exactly the budget
    assert (thinking.n_rounds, thinking.n_waits, thinking.stop_reason) == (1, 1, "budget")


def test_a_forced_request_that_ends_before_the_budget_stops_the_run(wait_cfg, tk):
    """Then the engine does not replace the stop token, and nothing it forces is valid."""
    engine = FakeEngine(FakeTokenizer(), script=lambda prompt, params: GenResult([60, 61, 62], "stop", THINK_END))
    with pytest.raises(RuntimeError, match="Wait-Insertion greift nicht: Denkphase endete nach 3 statt 8 Tokens"):
        forced(engine, 8, tk, wait_cfg)


def test_an_invalid_token_ends_a_forced_trace(wait_cfg, tk):
    tokens = [60, WAIT, 61, tk.vocab_size, 62, 63, 64, 65]
    engine = FakeEngine(FakeTokenizer(), script=lambda prompt, params: GenResult(tokens, "length", None))
    assert forced(engine, 8, tk, wait_cfg) == Thinking([60, WAIT, 61], 1, 1, "invalid_token")


@pytest.mark.parametrize("budget", [1, 5, 6, 8, 12, 16])
def test_a_smaller_budget_is_the_head_of_a_trace_forced_to_a_larger_one(wait_cfg, tk, budget):
    trace = forced(FakeEngine(FakeTokenizer()), 16, tk, wait_cfg)
    direct = forced(FakeEngine(FakeTokenizer()), budget, tk, wait_cfg)
    assert cut(trace.tokens, trace.stop_reason, budget, tk) == direct
    assert cut(array("i", trace.tokens), trace.stop_reason, budget, tk) == direct      # as read back from disk


def test_a_trace_that_broke_off_gives_no_thinking_phase_beyond_the_break(tk):
    broken = [60, WAIT, 61]                         # the trace ended on an invalid token after three tokens
    assert cut(broken, "invalid_token", 2, tk) == Thinking([60, WAIT], 1, 1, "budget")
    assert cut(broken, "invalid_token", 3, tk) == Thinking(broken, 1, 1, "budget")
    assert cut(broken, "invalid_token", 8, tk) == Thinking(broken, 1, 1, "invalid_token")


def test_self_test_passes_if_the_engine_writes_wait_in_place_of_a_stop_token(tk):
    tok = FakeTokenizer()
    engine = FakeEngine(tok)
    run(check_wait(engine, [50, 51], tk))

    first_token = tok.encode("4}")[0]               # what the model writes first when asked greedily
    assert [params for _, params in engine.calls] == [
        GenParams(1, (), 0.0, 1.0, None),
        GenParams(1, (first_token,), 0.0, 1.0, None, wait_id=WAIT)]


def test_self_test_fails_if_the_engine_ignores_the_wait_token(tk):
    engine = FakeEngine(FakeTokenizer())
    engine.script = lambda prompt, params: engine._default(prompt, replace(params, wait_id=None))
    with pytest.raises(RuntimeError, match="Wait-Insertion ist in der Engine nicht aktiv"):
        run(check_wait(engine, [50, 51], tk))


@pytest.mark.parametrize("answers", [
    [[60], [61]],               # the second request picks another token: nothing is shown either way
    [[WAIT], None],             # the model starts with the wait token by itself
    [[], None],                 # the model ends at once
])
def test_self_test_does_not_stop_a_run_when_it_shows_nothing(tk, caplog, answers):
    replies = iter(answers)
    engine = FakeEngine(FakeTokenizer(), script=lambda prompt, params: GenResult(next(replies), "length", None))
    with caplog.at_level("WARNING", logger="infgen"):
        run(check_wait(engine, [50, 51], tk))
    assert "Selbsttest der Wait-Insertion ohne Aussage" in caplog.text
    assert len(engine.calls) == sum(a is not None for a in answers)


def test_the_request_tells_vllm_which_tokens_the_wait_token_replaces():
    kwargs = sampling_kwargs(GenParams(64, (THINK_END, EOS), 1.0, 0.95, 7, 20, 1.5, wait_id=WAIT))
    assert kwargs["extra_args"] == {"cab_wait": {"wait_id": WAIT, "stop_ids": [THINK_END, EOS]}}
    assert kwargs["stop_token_ids"] == [THINK_END, EOS] and kwargs["max_tokens"] == 64


def test_answer_phase_is_greedy_whatever_the_model_samples_with(tk):
    engine = FakeEngine(FakeTokenizer())
    result = run(answer(engine, [50, 51], [60, 61], tk, 16, lambda n: None))

    ((prompt, params),) = engine.calls
    assert prompt == [50, 51, 60, 61, THINK_END, *tk.trigger_ids]
    assert params == GenParams(max_tokens=16, stop_ids=(THINK_END, EOS), temperature=0.0, top_p=1.0,
                               seed=None, top_k=0, presence_penalty=0.0)
    assert result == GenResult(FakeTokenizer().encode("4}"), "stop", EOS)


def test_every_setting_of_the_token_distribution_goes_to_vllm_explicitly():
    assert sampling_kwargs(GenParams(64, (THINK_END, EOS), 1.0, 0.95, 7, 20, 1.5)) == {
        "max_tokens": 64, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5,
        "min_p": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
        "seed": 7, "stop_token_ids": [THINK_END, EOS], "detokenize": False, "skip_special_tokens": False,
    }
    greedy = sampling_kwargs(GenParams(16, (THINK_END, EOS), 0.0, 1.0, None))
    assert (greedy["temperature"], greedy["top_k"], greedy["presence_penalty"], greedy["seed"]) == (0.0, 0, 0.0, None)


# ------------------------------------------------------------------- tokenizer ---

def test_token_spec_collects_the_special_tokens(cfg, model, generation_config):
    generation_config["eos"] = [EOS, 7]             # the model repository declares a second EOS token
    tk = token_spec(FakeTokenizer(), cfg, model)

    assert (tk.think_end_id, tk.wait_ids, tk.eos_ids) == (THINK_END, (WAIT,), (EOS, 7))
    assert tk.stop_ids == (THINK_END, EOS, 7)
    assert tk.trigger_ids == tuple(FakeTokenizer().encode(cfg.answer.trigger))
    assert tk.vocab_size == len(FakeTokenizer())


@pytest.mark.parametrize("missing, message", [
    (" Wait", "m-small: ' Wait' ist kein Einzeltoken"),
    ("</think>", "m-small: '</think>' ist kein Einzeltoken"),
])
def test_wait_and_think_end_must_each_be_one_token(cfg, model, generation_config, missing, message):
    specials = {text: token for text, token in SPECIALS.items() if text != missing}
    with pytest.raises(ValueError, match=message):
        token_spec(FakeTokenizer(specials=specials), cfg, model)


# --------------------------------------------------------------- chat template ---

def test_a_template_that_leaves_thinking_open_passes(cfg, model):
    for style in ("prefilled", "bare"):
        tok = FakeTokenizer(style)
        check_thinking_open(tok, cfg, model)
        assert all(kwargs == {"enable_thinking": True} for kwargs in tok.template_kwargs)


def test_a_model_with_thinking_switched_off_is_refused(cfg, model):
    silent = replace(model, chat_template_kwargs={})        # e.g. enable_thinking forgotten
    with pytest.raises(ValueError, match="m-small: das Chat-Template schließt die Thinking-Phase selbst"):
        check_thinking_open(FakeTokenizer(), cfg, silent)


@pytest.mark.parametrize("style", ["prefilled", "bare"])
def test_prompt_ends_with_exactly_one_open_thinking_block(cfg, model, style):
    tok = FakeTokenizer(style)
    text = prompt_text(tok, cfg, model, QUESTION)

    assert text.endswith("<|assistant|><think>\n") and text.count("<think>") == 1
    assert f"<|system|>{cfg.prompt.system}\n<|user|>{QUESTION}\n" in text
    assert tok.template_kwargs == [{"enable_thinking": True}]
    assert tok.decode(prompt_ids(tok, text)) == text
