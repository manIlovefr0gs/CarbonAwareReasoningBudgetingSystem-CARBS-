"""Thinking and answer phase against an abstract engine protocol """
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Protocol

from .config import ThinkingCfg

TokenCounter = Callable[[int], None]


@dataclass(frozen=True)
class GenParams:
    max_tokens: int
    stop_ids: tuple[int, ...]
    temperature: float
    top_p: float
    seed: int | None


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


def derive_seed(run_seed: int, sample_id: str, round_: int) -> int:
    """Seed per question and round – independent of model and budget."""
    return int(hashlib.sha256(f"{run_seed}|{sample_id}|{round_}".encode()).hexdigest()[:8], 16)


def _valid_prefix(tokens: list[int], tk: TokenSpec) -> int:
    """Length of the prefix with valid token IDs (vLLM would reject invalid ones when they are fed back)."""
    return next((i for i, t in enumerate(tokens) if not 0 <= t < tk.vocab_size), len(tokens))


async def think(engine: Engine, prompt: list[int], budget: int | None, tk: TokenSpec,
                cfg: ThinkingCfg, seed_of: Callable[[int], int], on_tokens: TokenCounter) -> Thinking:
    """Budget forcing by wait insertion; budget=None → natural run up to natural_cap."""
    if budget is None:
        params = GenParams(cfg.natural_cap, tk.stop_ids, cfg.temperature, cfg.top_p, seed_of(1))
        res = await engine.generate(prompt, params, on_tokens)
        k = _valid_prefix(res.token_ids, tk)
        if k < len(res.token_ids):
            return Thinking(res.token_ids[:k], 1, 0, "invalid_token")
        if res.finish_reason == "length":
            return Thinking(res.token_ids, 1, 0, "cap")
        reason = "think_end" if res.stop_token == tk.think_end_id else "eos"
        return Thinking(res.token_ids, 1, 0, reason)

    tokens: list[int] = []
    rounds = waits = 0
    while len(tokens) < budget:
        if rounds == cfg.max_rounds:
            return Thinking(tokens, rounds, waits, "round_limit")
        rounds += 1
        params = GenParams(budget - len(tokens), tk.stop_ids, cfg.temperature, cfg.top_p, seed_of(rounds))
        res = await engine.generate(prompt + tokens, params, on_tokens)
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
    """Answer phase: forced end of thinking + trigger, greedy."""
    ids = [*prompt, *thinking, tk.think_end_id, *tk.trigger_ids]
    res = await engine.generate(ids, GenParams(max_tokens, tk.stop_ids, 0.0, 1.0, None), on_tokens)
    k = _valid_prefix(res.token_ids, tk)
    if k < len(res.token_ids):
        return GenResult(res.token_ids[:k], "invalid_token", None)
    return res
