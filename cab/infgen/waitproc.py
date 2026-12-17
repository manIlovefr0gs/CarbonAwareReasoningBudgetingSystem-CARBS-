"""vLLM logits processor: "Wait" in place of the end of thinking, within one request.

Budget forcing by wait insertion (Muennighoff et al. 2025, Ghosal et al. 2025): if the model ends
its thinking phase before the budget, "Wait" is appended and the model thinks on. The thesis did
this in rounds, one request per insertion. This processor does it inside a single request.

For a request that asks for it, every step moves the probability of the tokens that would end the
thinking phase (</think>, EOS) onto the wait token and removes these tokens. The model can then no
longer stop; whenever it would have stopped, it writes the wait token. The request ends through
max_tokens, i.e. exactly at the budget; the generator closes the thinking phase itself when it
starts the answer phase.

vLLM runs custom processors after penalties and before temperature, top-k and top-p. The shift is
therefore written into the logits such that it holds after the temperature T is applied:
    wait' = T · log( exp(wait / T) + Σ exp(stop_i / T) ),   stop_i' = -inf
Before top-k and top-p the wait token then has exactly the probability that it and the stop tokens
had together, and no other token changes.

vLLM imports this module in the process that takes the requests and in the one that runs the model.
It is selected with AsyncEngineArgs(logits_processors=["cab.infgen.waitproc:WaitProcessor"]) and
switched on per request with SamplingParams(extra_args={"cab_wait": {"wait_id": …, "stop_ids": […]}}).
Written for and checked with vLLM 0.34.0; the interface is still marked as subject to change.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor, LogitsProcRequestState

from .forcing import WAIT_ARG

if TYPE_CHECKING:
    import torch
    from vllm.sampling_params import SamplingParams

MAX_STOPS = 8       # stop tokens per request: </think> and the EOS tokens of the model


def wait_args(sampling_params: SamplingParams) -> tuple[int, list[int]] | None:
    """(wait token, stop tokens) if the request asks for wait insertion, else None. ValueError if malformed."""
    raw = (sampling_params.extra_args or {}).get(WAIT_ARG)
    if raw is None:
        return None
    try:
        wait_id, stop_ids = raw["wait_id"], list(raw["stop_ids"])
    except (TypeError, KeyError):
        raise ValueError(f"{WAIT_ARG}: erwartet {{'wait_id': int, 'stop_ids': [int, …]}}") from None
    if not all(type(i) is int and i >= 0 for i in (wait_id, *stop_ids)):
        raise ValueError(f"{WAIT_ARG}: Token-IDs müssen ganze Zahlen ≥ 0 sein")
    if not 1 <= len(stop_ids) <= MAX_STOPS:
        raise ValueError(f"{WAIT_ARG}: 1 bis {MAX_STOPS} Stop-Tokens erwartet, erhalten {len(stop_ids)}")
    if wait_id in stop_ids:
        raise ValueError(f"{WAIT_ARG}: das Wait-Token darf kein Stop-Token sein")
    return wait_id, stop_ids


def shift_to_wait(logits: torch.Tensor, slots: torch.Tensor, active: torch.Tensor, temperature: torch.Tensor,
                  ids: torch.Tensor, used: torch.Tensor) -> torch.Tensor:
    """Move the probability of the stop tokens onto the wait token, in place, for the rows of active requests.

    logits [rows, vocab]; slots [rows] is the request slot of each row. The other arguments are indexed
    by slot: active [slots], temperature [slots], ids [slots, 1 + MAX_STOPS] with the wait token in
    column 0, used [slots, 1 + MAX_STOPS] (False marks padding, which repeats the first stop token).
    Rows of inactive requests get their own values written back.
    """
    import torch

    act = active[slots]                                     # [rows]
    idx = ids[slots]                                        # [rows, k]
    real = used[slots]                                      # [rows, k]
    taking_part = real & act.unsqueeze(1)
    t = temperature[slots].unsqueeze(1)                     # [rows, 1]

    picked = logits.gather(1, idx)                          # [rows, k]
    part = picked.masked_fill(~taking_part, float("-inf"))
    sampled = t > 0
    safe_t = torch.where(sampled, t, torch.ones_like(t))
    merged = torch.where(sampled.squeeze(1),
                         safe_t.squeeze(1) * torch.logsumexp(part / safe_t, dim=1),
                         part.max(dim=1).values)            # greedy: the limit of the line above for T → 0

    new = picked.masked_fill(taking_part, float("-inf"))    # stop tokens of active rows are removed …
    new[:, 0] = torch.where(act, merged, picked[:, 0])      # … and the wait token takes their probability
    new = torch.where(real, new, new[:, 1:2])               # padding writes what the token it repeats gets
    logits.scatter_(1, idx, new)
    return logits


class WaitProcessor(LogitsProcessor):
    """Per request slot: whether wait insertion is on, with which tokens and at which temperature."""

    def __init__(self, vllm_config, req_states: LogitsProcRequestState):
        n = req_states.max_num_reqs
        self.device = req_states.device
        self.vocab_size = req_states.vocab_size
        # Written on the host in add_request() and copied to the device before the next step.
        self.active = np.zeros(n, dtype=bool)
        self.temperature = np.ones(n, dtype=np.float32)
        self.ids = np.zeros((n, 1 + MAX_STOPS), dtype=np.int64)
        self.used = np.zeros((n, 1 + MAX_STOPS), dtype=bool)
        self._staged = True
        self._on_device: tuple | None = None

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        wait_args(sampling_params)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        """Slots are reused, so every field of the slot is set again here."""
        args = wait_args(sampling_params)
        self._staged = True
        self.active[req_idx] = args is not None
        if args is None:
            return False
        wait_id, stop_ids = args
        if max(wait_id, *stop_ids) >= self.vocab_size:
            raise ValueError(f"{WAIT_ARG}: Token-ID außerhalb des Vokabulars ({self.vocab_size})")
        k = 1 + len(stop_ids)
        self.ids[req_idx, :k] = [wait_id, *stop_ids]
        self.ids[req_idx, k:] = stop_ids[0]
        self.used[req_idx] = np.arange(1 + MAX_STOPS) < k
        self.temperature[req_idx] = sampling_params.temperature
        return True

    def apply_staged_writes(self) -> None:
        if not self._staged:
            return
        import torch
        self._on_device = tuple(torch.from_numpy(a.copy()).to(self.device)
                                for a in (self.active, self.temperature, self.ids, self.used))
        self._staged = False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not self.active[ctx.idx_mapping_np].any():
            return logits
        self.apply_staged_writes()
        return shift_to_wait(logits, ctx.expanded_idx_mapping.long(), *self._on_device)
