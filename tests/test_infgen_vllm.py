"""The calls of the inference generator into vLLM, checked against the installed vLLM itself.

Skipped where vLLM is missing. No model is loaded and no GPU is needed: only the argument
objects of vLLM are built, which validate what they are given.
"""
import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")

from cab.infgen.config import load_config                              # noqa: E402
from cab.infgen.engine import VLLMEngine, sampling_kwargs              # noqa: E402
from cab.infgen.forcing import GenParams, GenResult                    # noqa: E402
from infgen_fakes import EOS, THINK_END, WAIT, write_config            # noqa: E402

THINKING = GenParams(32000, (THINK_END, EOS), 1.0, 0.95, 7, 20, 1.5)   # sampled as the model card recommends
ANSWER = GenParams(512, (THINK_END, EOS), 0.0, 1.0, None)              # greedy


def sampling_params(params: GenParams):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    return SamplingParams(**sampling_kwargs(params), output_kind=RequestOutputKind.DELTA)


def test_vllm_accepts_the_sampling_of_the_thinking_phase():
    sp = sampling_params(THINKING)
    assert (sp.temperature, sp.top_p, sp.top_k, sp.presence_penalty) == (1.0, 0.95, 20, 1.5)
    assert (sp.min_p, sp.frequency_penalty, sp.repetition_penalty) == (0.0, 0.0, 1.0)
    assert (sp.max_tokens, sp.seed, sp.stop_token_ids) == (32000, 7, [THINK_END, EOS])
    assert (sp.detokenize, sp.skip_special_tokens) == (False, False)


def test_vllm_accepts_the_greedy_answer_phase():
    sp = sampling_params(ANSWER)
    assert (sp.temperature, sp.top_p, sp.top_k, sp.presence_penalty) == (0.0, 1.0, 0, 0.0)
    assert (sp.max_tokens, sp.seed, sp.stop_token_ids) == (512, None, [THINK_END, EOS])


def test_vllm_takes_the_wait_token_of_a_forced_request_along():
    sp = sampling_params(replace(THINKING, max_tokens=16000, wait_id=WAIT))
    assert sp.extra_args == {"cab_wait": {"wait_id": WAIT, "stop_ids": [THINK_END, EOS]}}
    assert (sp.max_tokens, sp.stop_token_ids, sp.min_tokens) == (16000, [THINK_END, EOS], 0)
    assert not sampling_params(THINKING).extra_args            # natural run and answer phase: no wait insertion


def test_settings_left_out_by_the_generator_are_switched_off_in_vllm():
    """top_k = 0 and presence_penalty = 0.0 must mean "off", as the configs say."""
    from vllm import SamplingParams
    default = SamplingParams()
    assert (default.top_k, default.presence_penalty, default.min_p,
            default.frequency_penalty, default.repetition_penalty) == (0, 0.0, 0.0, 0.0, 1.0)


def test_engine_hands_its_arguments_to_vllm(tmp_path, monkeypatch):
    from vllm.v1.engine.async_llm import AsyncLLM
    seen = {}

    def from_engine_args(cls, engine_args, *args, **kwargs):
        seen["args"] = engine_args
        return "llm"

    monkeypatch.setattr(AsyncLLM, "from_engine_args", classmethod(from_engine_args))
    cfg = load_config(write_config(tmp_path / "c.toml"))
    (model,) = cfg.models
    engine = VLLMEngine(cfg, model)

    args = seen["args"]
    assert (args.model, args.revision, args.tokenizer_revision) == ("org/m-small", "abc123", "abc123")
    assert args.generation_config == "vllm"                 # no sampling defaults from the model repository
    assert (args.dtype, args.max_model_len, args.max_num_seqs) == ("bfloat16", 2000, 2)
    assert (args.gpu_memory_utilization, args.tensor_parallel_size) == (0.9, 1)
    assert (args.enable_prefix_caching, args.seed) == (True, 42)
    assert (args.logits_processors, args.language_model_only) == (None, False)     # as in the thesis runs
    # warm-up: once greedy as in the answer phase, once sampled as in the thinking phase of this model
    assert engine._warm == [GenParams(16, (), 0.0, 1.0, None), GenParams(16, (), 1.0, 0.95, 1, 20, 1.5)]


def test_engine_loads_the_wait_processor_for_forcing_in_one_request(tmp_path, monkeypatch):
    from vllm.v1.engine.async_llm import AsyncLLM
    seen = {}
    monkeypatch.setattr(AsyncLLM, "from_engine_args",
                        classmethod(lambda cls, engine_args, *args, **kwargs: seen.update(args=engine_args)))
    cfg = load_config(write_config(tmp_path / "c.toml", budgets="[8, 16]", thinking_extra='forcing = "wait"'))
    cfg = replace(cfg, engine=replace(cfg.engine, language_model_only=True))
    VLLMEngine(cfg, cfg.models[0])

    assert seen["args"].logits_processors == ["cab.infgen.waitproc:WaitProcessor"]
    assert seen["args"].language_model_only is True


def test_generate_passes_real_sampling_params_and_strips_the_stop_token():
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    class FakeLLM:
        async def generate(self, prompt, sampling_params, request_id):
            self.seen = (prompt, sampling_params)
            yield _output([60, 61], finished=False)
            yield _output([THINK_END], finished=True, finish_reason="stop", stop_reason=THINK_END)

    engine = VLLMEngine.__new__(VLLMEngine)                 # without building a vLLM engine
    engine._llm = FakeLLM()
    counted = []
    result = asyncio.run(engine.generate([50, 51], THINKING, counted.append))

    assert result == GenResult([60, 61], "stop", THINK_END)
    assert counted == [2, 1]
    prompt, sp = engine._llm.seen
    assert prompt == {"prompt_token_ids": [50, 51]}
    assert isinstance(sp, SamplingParams) and sp.output_kind == RequestOutputKind.DELTA
    assert (sp.temperature, sp.top_p, sp.top_k, sp.presence_penalty, sp.seed) == (1.0, 0.95, 20, 1.5, 7)


def _output(token_ids, finished, finish_reason=None, stop_reason=None):
    completion = SimpleNamespace(token_ids=token_ids, finish_reason=finish_reason, stop_reason=stop_reason)
    return SimpleNamespace(outputs=[completion], finished=finished)
