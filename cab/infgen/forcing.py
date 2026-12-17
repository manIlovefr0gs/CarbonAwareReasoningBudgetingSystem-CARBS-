"""Thinking and answer phase against an abstract engine protocol """
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from typing import Callable, Protocol, Sequence

from .config import ModelCfg, ThinkingCfg

TokenCounter = Callable[[int], None]
log = logging.getLogger("infgen")
WAIT_ARG = "cab_wait"       # key in the extra_args of a vLLM request that asks for wait insertion (see waitproc)


@dataclass(frozen=True)
class GenParams:
    max_tokens: int
    stop_ids: tuple[int, ...]
    temperature: float
    top_p: float
    seed: int | None
    top_k: int = 0                  # 0 = off
    presence_penalty: float = 0.0   # 0.0 = off
    wait_id: int | None = None      # set: the engine puts this token in place of every stop token


@dataclass(frozen=True)
class GenResult:
    token_ids: list[int]        # without the final stop token
    finish_reason: str          # "stop" | "length" (answer also: "invalid_token")
    stop_token: int | None      # stop token that ended generation on "stop", if known


class Engine(Protocol):
    async def generate(self, prompt_ids: list[int], params: GenParams,
                       on_tokens: TokenCounter) -> GenResult: ...


@dataclass(frozen=True)
class TokenSpec:
    think_end_id: int
    eos_ids: tuple[int, ...]
    wait_ids: tuple[int, ...]
    trigger_ids: tuple[int, ...]
    vocab_size: int

    @property
    def stop_ids(self) -> tuple[int, ...]:
        return (self.think_end_id, *self.eos_ids)


@dataclass(frozen=True)
class Thinking:
    tokens: list[int]
    n_rounds: int
    n_waits: int
    stop_reason: str            # budget | round_limit | invalid_token | think_end | eos | cap
    # n_waits: with forcing in rounds the number of inserted cues; with forcing in one request the
    # number of wait tokens in the trace, because the insertion happens inside the engine.


def derive_seed(run_seed: int, sample_id: str, round_: int) -> int:
    """Seed per question and round – independent of model and budget."""
    return int(hashlib.sha256(f"{run_seed}|{sample_id}|{round_}".encode()).hexdigest()[:8], 16)


def _valid_prefix(tokens: list[int], tk: TokenSpec) -> int:
    """Length of the prefix with valid token IDs (vLLM would reject invalid ones when they are fed back)."""
    return next((i for i, t in enumerate(tokens) if not 0 <= t < tk.vocab_size), len(tokens))


async def think(engine: Engine, prompt: list[int], budget: int | None, tk: TokenSpec,
                cfg: ThinkingCfg, model: ModelCfg, seed_of: Callable[[int], int],
                on_tokens: TokenCounter) -> Thinking:
    """Budget forcing by wait insertion; budget=None → natural run up to natural_cap.

    The thinking phase is sampled with the settings of the model. cfg.forcing decides how the cue
    gets into the trace: "rounds" sends one request per insertion, "wait" a single request in
    which the engine itself writes the cue instead of a stop token (waitproc).
    """
    def sampled(max_tokens: int, round_: int) -> GenParams:
        return GenParams(max_tokens, tk.stop_ids, model.temperature, model.top_p, seed_of(round_),
                         model.top_k, model.presence_penalty)

    if budget is None:
        res = await engine.generate(prompt, sampled(cfg.natural_cap, 1), on_tokens)
        k = _valid_prefix(res.token_ids, tk)
        if k < len(res.token_ids):
            return Thinking(res.token_ids[:k], 1, 0, "invalid_token")
        if res.finish_reason == "length":
            return Thinking(res.token_ids, 1, 0, "cap")
        reason = "think_end" if res.stop_token == tk.think_end_id else "eos"
        return Thinking(res.token_ids, 1, 0, reason)

    if cfg.forcing == "wait":
        wait_id = tk.wait_ids[0]
        res = await engine.generate(prompt, replace(sampled(budget, 1), wait_id=wait_id), on_tokens)
        k = _valid_prefix(res.token_ids, tk)
        tokens = res.token_ids[:k]
        if k < len(res.token_ids):
            return Thinking(tokens, 1, tokens.count(wait_id), "invalid_token")
        if res.finish_reason != "length" or len(tokens) != budget:
            # A stop token got through, so the engine does not replace it: nothing forced is valid.
            raise RuntimeError(f"Wait-Insertion greift nicht: Denkphase endete nach {len(tokens)} statt "
                               f"{budget} Tokens ({res.finish_reason}) – läuft vLLM mit dem Wait-Prozessor?")
        return Thinking(tokens, 1, tokens.count(wait_id), "budget")

    tokens: list[int] = []
    rounds = waits = 0
    while len(tokens) < budget:
        if rounds == cfg.max_rounds:
            return Thinking(tokens, rounds, waits, "round_limit")
        rounds += 1
        res = await engine.generate(prompt + tokens, sampled(budget - len(tokens), rounds), on_tokens)
        k = _valid_prefix(res.token_ids, tk)
        tokens += res.token_ids[:k]
        if k < len(res.token_ids):
            return Thinking(tokens, rounds, waits, "invalid_token")
        room = budget - len(tokens)
        if res.finish_reason == "stop" and room > 0:
            tokens += tk.wait_ids[:room]
            waits += 1
    return Thinking(tokens, rounds, waits, "budget")


async def answer(engine: Engine, prompt: list[int], thinking: list[int], tk: TokenSpec,
                 max_tokens: int, on_tokens: TokenCounter) -> GenResult:
    """Answer phase: forced end of thinking + trigger, greedy (no top-k, no penalty)."""
    ids = [*prompt, *thinking, tk.think_end_id, *tk.trigger_ids]
    res = await engine.generate(ids, GenParams(max_tokens, tk.stop_ids, 0.0, 1.0, None), on_tokens)
    k = _valid_prefix(res.token_ids, tk)
    if k < len(res.token_ids):
        return GenResult(res.token_ids[:k], "invalid_token", None)
    return res


def cut(tokens: Sequence[int], stop_reason: str, budget: int, tk: TokenSpec) -> Thinking:
    """The thinking phase of a smaller budget, taken from a trace that was forced to a larger one.

    Forcing treats every position below the budget alike and looks at nothing that comes later, so
    the first `budget` tokens of the longer trace are what a run with this budget produces. A trace
    that broke off before `budget` (invalid token) leaves the smaller budget without an answer too.
    """
    head = list(tokens[:budget])
    waits = head.count(tk.wait_ids[0])
    if len(head) == budget:
        return Thinking(head, 1, waits, "budget")
    return Thinking(head, 1, waits, stop_reason)


async def check_wait(engine: Engine, prompt: list[int], tk: TokenSpec) -> None:
    """Fail before any measurement if the engine does not put the wait token in place of a stop token.

    Greedy decoding picks the same first token again. Declared as the stop token of a second request,
    it has to come out as the wait token. If it ends the request instead, the replacement is not
    active in this engine. If the second request picks another token (two requests are not computed
    bit for bit alike), the test says nothing; think() then stops the run at the first forced request
    that ends before its budget.
    """
    wait_id = tk.wait_ids[0]
    first = await engine.generate(prompt, GenParams(1, (), 0.0, 1.0, None), lambda _: None)
    if len(first.token_ids) != 1 or first.token_ids[0] == wait_id:
        log.warning("Selbsttest der Wait-Insertion ohne Aussage (erstes Token: %s)", first.token_ids)
        return
    forced = await engine.generate(prompt, GenParams(1, (first.token_ids[0],), 0.0, 1.0, None, wait_id=wait_id),
                                   lambda _: None)
    if forced.token_ids == [wait_id]:
        log.info("Selbsttest der Wait-Insertion bestanden")
    elif forced.finish_reason == "stop":
        raise RuntimeError(f"Wait-Insertion ist in der Engine nicht aktiv: das Stop-Token {first.token_ids[0]} hat "
                           f"die Anfrage beendet, statt durch das Wait-Token {wait_id} ersetzt zu werden – "
                           f"vLLM-Version und Wait-Prozessor prüfen")
    else:
        log.warning("Selbsttest der Wait-Insertion ohne Aussage (Token %s statt %s)", forced.token_ids,
                    first.token_ids)
