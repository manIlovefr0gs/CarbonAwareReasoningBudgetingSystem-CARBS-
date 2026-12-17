"""vLLM connection and tokenizer preparation """
from __future__ import annotations

import asyncio
import logging
import os
import uuid

from .config import Config, ModelCfg
from .forcing import WAIT_ARG, GenParams, GenResult, TokenCounter, TokenSpec

log = logging.getLogger("infgen")
WAIT_PROCESSOR = "cab.infgen.waitproc:WaitProcessor"    # loaded by vLLM in its own processes
WAIT_VLLM = "0.34.0"        # the interface for logits processors is still changing; checked with this version

# vLLM is imported only where the engine is built and used, so that the checks in this
# module also run on a machine without vLLM.


def load_tokenizer(model: ModelCfg):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model.hf_id, revision=model.revision)


def token_spec(tok, cfg: Config, model: ModelCfg) -> TokenSpec:
    end = tok.encode(cfg.thinking.think_end, add_special_tokens=False)
    if len(end) != 1:
        raise ValueError(f"{model.name}: {cfg.thinking.think_end!r} ist kein Einzeltoken ({end})")
    eos = {tok.eos_token_id} - {None}
    try:
        from transformers import GenerationConfig
        extra = GenerationConfig.from_pretrained(model.hf_id, revision=model.revision).eos_token_id
        eos |= set(extra if isinstance(extra, list) else [extra]) - {None}
    except OSError:
        pass                                    # model without generation_config.json
    if not eos:
        raise ValueError(f"{model.name}: kein EOS-Token gefunden")
    wait = tok.encode(cfg.thinking.wait, add_special_tokens=False)
    if len(wait) != 1:      # forcing within a single request can put only one token in place of think_end
        raise ValueError(f"{model.name}: {cfg.thinking.wait!r} ist kein Einzeltoken ({wait})")
    return TokenSpec(
        think_end_id=end[0],
        eos_ids=tuple(sorted(eos)),
        wait_ids=tuple(wait),
        trigger_ids=tuple(tok.encode(cfg.answer.trigger, add_special_tokens=False)),
        vocab_size=len(tok),
    )


def _chat(tok, cfg: Config, model: ModelCfg, question: str, generation_prompt: bool = True) -> str:
    messages = [{"role": "system", "content": cfg.prompt.system},
                {"role": "user", "content": question}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt,
                                   **model.chat_template_kwargs)


def check_thinking_open(tok, cfg: Config, model: ModelCfg) -> None:
    """The chat template must not close the thinking phase by itself.

    Models that think only on request get an empty, already closed thinking block from their
    template. prompt_text would then open a second block behind it.
    """
    text = _chat(tok, cfg, model, "1 + 1 = ?")
    head = _chat(tok, cfg, model, "1 + 1 = ?", generation_prompt=False)
    opening = text[len(head):] if text.startswith(head) else text     # what the template adds for the answer
    if cfg.thinking.think_end in opening:
        raise ValueError(f"{model.name}: das Chat-Template schließt die Thinking-Phase selbst ({opening!r}) – "
                         f"Thinking über chat_template_kwargs einschalten")


def prompt_text(tok, cfg: Config, model: ModelCfg, question: str) -> str:
    text = _chat(tok, cfg, model, question)
    return text if text.endswith(cfg.prompt.think_start) else text + cfg.prompt.think_start


def prompt_ids(tok, text: str) -> list[int]:
    ids = tok(text, add_special_tokens=False)["input_ids"]   # BOS is already in the template
    if tok.bos_token_id is not None and ids.count(tok.bos_token_id) > 1:
        raise ValueError("Prompt enthält mehrfaches BOS")
    return ids


def _check_wait_interface() -> None:
    """forcing = "wait" needs the logits-processor interface of vLLM's current model runner."""
    import vllm
    try:
        from . import waitproc  # noqa: F401
    except ImportError as e:
        raise RuntimeError(f'forcing = "wait" braucht vllm=={WAIT_VLLM}; installiert ist {vllm.__version__} '
                           f"({e})") from None
    if vllm.__version__ != WAIT_VLLM:
        log.warning("Wait-Insertion ist nur mit vllm==%s geprüft, installiert ist %s", WAIT_VLLM, vllm.__version__)


def sampling_kwargs(params: GenParams) -> dict:
    """Arguments for vLLM's SamplingParams.

    Every setting that shapes the token distribution is passed with each request, so the
    measurement depends neither on the defaults of vLLM nor on those of the model.
    """
    kwargs = {
        "max_tokens": params.max_tokens,
        "temperature": params.temperature,
        "top_p": params.top_p,
        "top_k": params.top_k,
        "presence_penalty": params.presence_penalty,
        "min_p": 0.0,                   # off
        "frequency_penalty": 0.0,       # off
        "repetition_penalty": 1.0,      # off
        "seed": params.seed,
        "stop_token_ids": list(params.stop_ids),
        "detokenize": False,
        "skip_special_tokens": False,
    }
    if params.wait_id is not None:      # wait insertion inside this request, see waitproc
        kwargs["extra_args"] = {WAIT_ARG: {"wait_id": params.wait_id, "stop_ids": list(params.stop_ids)}}
    return kwargs


class VLLMEngine:
    """Asynchronous vLLM engine; requests are sent only as token IDs."""

    def __init__(self, cfg: Config, model: ModelCfg):
        e = cfg.engine
        if e.batch_invariant:
            os.environ["VLLM_BATCH_INVARIANT"] = "1"   # must be set before the vLLM import

        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        processors = None
        if cfg.thinking.forcing == "wait":
            _check_wait_interface()
            processors = [WAIT_PROCESSOR]

        args = AsyncEngineArgs(
            model=model.hf_id, revision=model.revision, tokenizer_revision=model.revision,
            dtype=e.dtype, max_model_len=e.max_model_len, max_num_seqs=e.max_num_seqs,
            gpu_memory_utilization=e.gpu_memory_utilization,
            tensor_parallel_size=e.tensor_parallel_size,
            enable_prefix_caching=e.enable_prefix_caching,
            language_model_only=e.language_model_only,
            generation_config="vllm",     # no model defaults; stop tokens are passed explicitly
            seed=cfg.run.seed,
            logits_processors=processors,
        )
        self._llm = AsyncLLM.from_engine_args(args)
        self._warm = [GenParams(16, (), 0.0, 1.0, None),      # greedy, as in the answer phase
                      GenParams(16, (), model.temperature, model.top_p, 1,       # sampled, as in the thinking phase
                                model.top_k, model.presence_penalty)]

    async def generate(self, prompt_ids: list[int], params: GenParams,
                       on_tokens: TokenCounter) -> GenResult:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        sp = SamplingParams(**sampling_kwargs(params), output_kind=RequestOutputKind.DELTA)
        tokens: list[int] = []
        final = None
        async for out in self._llm.generate({"prompt_token_ids": prompt_ids}, sp, uuid.uuid4().hex):
            completion = out.outputs[0]
            if completion.token_ids:
                tokens.extend(completion.token_ids)
                on_tokens(len(completion.token_ids))
            if out.finished:
                final = completion
        if final is None or final.finish_reason not in ("stop", "length"):
            raise RuntimeError(f"vLLM-Anfrage abgebrochen: {getattr(final, 'finish_reason', None)}")
        stop = None
        if final.finish_reason == "stop":
            if tokens and tokens[-1] in params.stop_ids:
                stop = tokens.pop()
            elif isinstance(final.stop_reason, int):
                stop = final.stop_reason
        return GenResult(tokens, final.finish_reason, stop)

    async def warmup(self, prompt_ids: list[int], n: int = 4) -> None:
            for params in self._warm:
                await asyncio.gather(*(self.generate(prompt_ids, params, lambda _: None) for _ in range(n)))

    @staticmethod
    def preemptions() -> int | None:
        """Cumulative preemptions from the vLLM metrics (None if not available)."""
        try:
            from vllm.v1.metrics.reader import Counter, get_metrics_snapshot
            values = [m.value for m in get_metrics_snapshot()
                      if isinstance(m, Counter) and m.name == "vllm:num_preemptions"]
            return int(sum(values)) if values else None
        except Exception:
            return None

    def shutdown(self) -> None:
        self._llm.shutdown()
