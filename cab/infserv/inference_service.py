"""Inference module of the online service.

Takes a request and the budget chosen by the context loader, enforces the budget by
wait insertion (Ghosal et al., "Mirage of Test-Time Scaling"), measures the energy
and writes one InferenceRecord per request. Requests run one at a time, so the
measured energy belongs to exactly one request. CI, policy and CO2 are not handled here.
"""

from __future__ import annotations

import json
import logging
import re
import time
import threading
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol, Sequence

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"

__all__ = [
    "InferenceConfig",
    "InferenceRequest",
    "GenerationBackend",
    "HFBackend",
    "EnergyProvider",
    "NVMLProvider",
    "EnergyMeter",
    "EnergyMeasurement",
    "ThinkingResult",
    "generate_with_wait_insertion",
    "extract_gold",
    "extract_guess",
    "is_correct",
    "InferenceRecord",
    "InferenceService",
    "read_existing_ids",
    "append_record",
    "seed_for",
]


# same prompt as in the offline measurement, otherwise offline and online are not comparable
DEFAULT_SYSTEM_TEMPLATE = (
    "You are a math problem solver. Think step-by-step."
)

DEFAULT_ANSWER_TRIGGER = "\n\nSo the final answer is \\boxed{"


@dataclass(frozen=True)
class InferenceConfig:
    """Settings of the inference module. The prompt template is stored in every record."""

    do_sample: bool = True
    temperature: float = 0.6
    top_p: float = 0.95
    max_answer_tokens: int = 128
    wait_literal: str = " Wait"
    answer_trigger: str = DEFAULT_ANSWER_TRIGGER
    system_template: str = DEFAULT_SYSTEM_TEMPLATE
    max_rounds: int = 100
    seed_base: int = 42

    def __post_init__(self) -> None:
        if self.max_answer_tokens < 1:
            raise ValueError("max_answer_tokens muss >= 1 sein.")
        if self.max_rounds < 1:
            raise ValueError("max_rounds muss >= 1 sein.")
        if self.do_sample and not (0.0 < self.temperature):
            raise ValueError("temperature muss > 0 sein, wenn do_sample=True.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p muss in (0, 1] liegen.")



@dataclass(frozen=True)
class InferenceRequest:
    """A request to the online service.

    difficulty is given, not estimated. Without gold, correct in the record is None.
    ci_gco2_kwh and ci_bucket are only stored in the record.
    """

    request_id: int | str
    question: str
    difficulty: Optional[int] = None
    gold: Optional[str] = None
    ci_gco2_kwh: Optional[float] = None
    ci_bucket: Optional[int] = None


def seed_for(seed_base: int, request_id: int | str) -> int:
    """Seed per request, independent of the order. Strings use CRC32, since hash() differs between processes."""
    if isinstance(request_id, int):
        rid = request_id
    else:
        rid = zlib.crc32(str(request_id).encode("utf-8"))
    return (seed_base * 1_000_003 + rid) % (2**31 - 1)


class GenerationBackend(Protocol):
    """Interface to model and tokenizer.

    generate returns (kept_tokens, stopped, n_decoded): kept_tokens without the stop token,
    stopped is True if the round ended on a stop token, n_decoded counts all decoded tokens
    including the stop token. len(kept_tokens) + (1 if stopped else 0) <= max_new_tokens.
    """

    model_name: str

    @property
    def eos_id(self) -> int: ...

    @property
    def think_end_id(self) -> int: ...

    def encode_request(self, question: str, system_text: str) -> list[int]: ...

    def encode_text(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str: ...

    def generate(
        self,
        token_ids: Sequence[int],
        max_new_tokens: int,
        stop_ids: Sequence[int],
    ) -> tuple[list[int], bool, int]: ...

    def set_seed(self, seed: int) -> None: ...


class HFBackend:
    """Backend with transformers. The special token IDs are read from the tokenizer."""

    def __init__(self, model, tokenizer, model_name: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        think_end = tokenizer.encode("</think>", add_special_tokens=False)
        if len(think_end) != 1:
            raise ValueError(
                "'</think>' ist für dieses Modell kein einzelnes Special-Token "
                f"(IDs: {think_end}) — Wait-Insertion-Vertrag verletzt."
            )
        self._think_end_id = int(think_end[0])
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer ohne eos_token_id.")
        self._eos_id = int(tokenizer.eos_token_id)

    @classmethod
    def from_pretrained(cls, model_name: str, **model_kwargs) -> "HFBackend":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, trust_remote_code=True
        )
        kwargs = dict(dtype=torch.float16, device_map="auto", trust_remote_code=True)
        kwargs.update(model_kwargs)
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()
        return cls(model, tokenizer, model_name)

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def think_end_id(self) -> int:
        return self._think_end_id

    def encode_request(self, question: str, system_text: str) -> list[int]:
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_text},
                {"role": "user", "content": question},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        return list(self.tokenizer.encode(prompt, add_special_tokens=False))

    def encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special)

    def generate(
        self,
        token_ids: Sequence[int],
        max_new_tokens: int,
        stop_ids: Sequence[int],
    ) -> tuple[list[int], bool, int]:
        import torch

        cfg = self._gen_config
        device = self.model.device
        ids = torch.tensor([list(token_ids)], device=device, dtype=torch.long)
        mask = torch.ones_like(ids)
        with torch.no_grad():
            out = self.model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=cfg["do_sample"],
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                eos_token_id=list(stop_ids),  # stop inside generate, not cut afterwards
                pad_token_id=self._eos_id,
            )
        new = out[0, ids.shape[1]:].tolist()
        stopped = bool(new) and new[-1] in set(stop_ids)
        kept = new[:-1] if stopped else new
        return kept, stopped, len(new)

    def set_seed(self, seed: int) -> None:
        import random

        import torch

        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            import numpy as np

            np.random.seed(seed % (2**32 - 1))
        except ImportError:  # pragma: no cover
            pass

    def configure(self, cfg: InferenceConfig) -> None:
        """Sampling parameters from the service config."""
        self._gen_config = {
            "do_sample": cfg.do_sample,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
        }

    _gen_config = {"do_sample": True, "temperature": 0.6, "top_p": 0.95}


class EnergyProvider(Protocol):
    """Source of energy or power values of a GPU."""

    @property
    def has_counter(self) -> bool: ...

    def read_energy_mj(self) -> float: ...

    def read_power_w(self) -> float: ...


class NVMLProvider:
    """Energy from NVML: energy counter if available, otherwise power readings.
    create() returns None if NVML cannot be started."""

    def __init__(self, pynvml, handle, has_counter: bool) -> None:
        self._nvml = pynvml
        self._handle = handle
        self._has_counter = has_counter

    @classmethod
    def create(cls, device_index: int = 0) -> Optional["NVMLProvider"]:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                has_counter = True
            except Exception:
                has_counter = False
            logger.info(
                "NVML bereit (Energiezähler: %s)", "ja" if has_counter else "nein"
            )
            return cls(pynvml, handle, has_counter)
        except Exception as exc:  # pragma: no cover - hardware-dependent
            logger.warning("NVML-Init fehlgeschlagen: %s — Messung markiert ok=False", exc)
            return None

    @property
    def has_counter(self) -> bool:
        return self._has_counter

    def read_energy_mj(self) -> float:
        return float(self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle))

    def read_power_w(self) -> float:
        return float(self._nvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0


@dataclass(frozen=True)
class EnergyMeasurement:
    """Result of a measurement window; ok=False if nothing was measured."""

    energy_kwh: float
    elapsed_s: float
    avg_watts: float
    method: str  # "counter" | "polling" | "none"
    ok: bool


class EnergyMeter:
    """Measures the energy of one measurement window.

    With an energy counter: difference of two readings. Without: power readings in a
    thread, the first one on entry, so that short windows get a value too.
    Without a provider: ok=False.
    """

    def __init__(
        self, provider: Optional[EnergyProvider], poll_interval_s: float = 0.1
    ) -> None:
        self.provider = provider
        self.poll_interval_s = poll_interval_s
        self.result: Optional[EnergyMeasurement] = None
        self._samples: list[float] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._t0 = 0.0
        self._e0_mj = 0.0

    def __enter__(self) -> "EnergyMeter":
        self._t0 = time.time()
        if self.provider is None:
            return self
        if self.provider.has_counter:
            self._e0_mj = self.provider.read_energy_mj()
        else:
            self._samples = [self.provider.read_power_w()]
            self._running = True

            def _poll() -> None:
                while self._running:
                    try:
                        self._samples.append(self.provider.read_power_w())
                    except Exception:  # pragma: no cover
                        pass
                    time.sleep(self.poll_interval_s)

            self._thread = threading.Thread(target=_poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        elapsed = max(1e-9, time.time() - self._t0)
        if self.provider is None:
            self.result = EnergyMeasurement(0.0, elapsed, 0.0, "none", ok=False)
            return
        if self.provider.has_counter:
            delta_mj = self.provider.read_energy_mj() - self._e0_mj
            energy_kwh = max(0.0, delta_mj) / 3.6e9  # mJ to kWh
            avg_w = (max(0.0, delta_mj) / 1000.0) / elapsed
            self.result = EnergyMeasurement(energy_kwh, elapsed, avg_w, "counter", ok=True)
            return
        self._running = False
        if self._thread is not None:
            self._thread.join()
        avg_w = sum(self._samples) / max(1, len(self._samples))
        energy_kwh = (avg_w * elapsed) / 3.6e6  # Ws to kWh
        self.result = EnergyMeasurement(energy_kwh, elapsed, avg_w, "polling", ok=True)


@dataclass
class ThinkingResult:
    """Result of the thinking phase."""

    ids: list[int]
    n_waits: int
    n_rounds: int
    decoded_tokens: int
    hit_round_limit: bool


def generate_with_wait_insertion(
    backend: GenerationBackend,
    prompt_ids: Sequence[int],
    budget: int,
    *,
    wait_ids: Sequence[int],
    stop_ids: Sequence[int],
    max_rounds: int = 100,
) -> ThinkingResult:
    """Forces the thinking phase to budget tokens by wait insertion.

    The returned ids contain no stop token. They are shorter than budget only if
    max_rounds is reached (hit_round_limit=True) or the rest of the budget is too
    short for a whole wait sequence.
    """
    if budget < 1:
        raise ValueError(f"budget muss >= 1 sein, ist {budget}.")
    if not wait_ids:
        raise ValueError("wait_ids dürfen nicht leer sein.")

    ids: list[int] = list(prompt_ids)
    thinking: list[int] = []
    n_waits = 0
    rounds = 0
    decoded = 0
    hit_limit = False
    stop_set = set(stop_ids)

    while len(thinking) < budget:
        if rounds >= max_rounds:
            hit_limit = True
            break
        rounds += 1
        remaining = budget - len(thinking)
        kept, stopped, n_dec = backend.generate(
            ids, max_new_tokens=remaining, stop_ids=list(stop_ids)
        )
        decoded += n_dec
        kept = [t for t in kept[:remaining] if t not in stop_set]
        thinking.extend(kept)
        ids.extend(kept)
        if len(thinking) >= budget:
            break
        if stopped:
            room = budget - len(thinking)
            if room >= len(wait_ids):
                thinking.extend(wait_ids)
                ids.extend(wait_ids)
                n_waits += 1
            else:
                break
        elif not kept:
            # nothing generated and no stop: avoid an endless loop
            hit_limit = True
            break

    return ThinkingResult(
        ids=thinking,
        n_waits=n_waits,
        n_rounds=rounds,
        decoded_tokens=decoded,
        hit_round_limit=hit_limit,
    )


NUM_RE = re.compile(r"[-+]?\d+(?:[,.]\d+)*")
_TAIL_CHARS = 200


def extract_gold(answer_field: str) -> str:
    """Gold answer from the GSM8K format '... #### 42'."""
    if "####" not in answer_field:
        return answer_field.strip()
    return answer_field.split("####", 1)[1].strip().replace(",", "")


def _last_number(text: str) -> Optional[str]:
    matches = NUM_RE.findall(text)
    return matches[-1].replace(",", "") if matches else None


def extract_guess(text: str) -> Optional[str]:
    """Numeric model answer, in this order: last closed \\boxed{...}, open \\boxed{...
    at the end (answer cut off), ANSWER: x, #### x, last number in the last 200 characters.
    """
    closed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if closed:
        num = _last_number(closed[-1])
        if num is not None:
            return num
    open_boxes = re.findall(r"\\boxed\{([^{}]*)$", text)
    if open_boxes:
        num = _last_number(open_boxes[-1])
        if num is not None:
            return num
    m = re.search(r"ANSWER:\s*(-?\d+(?:,\d+)*)", text)
    if m:
        return m.group(1).replace(",", "")
    if "####" in text:
        num = NUM_RE.search(text.split("####", 1)[1])
        if num:
            return num.group(0).replace(",", "")
    return _last_number(text[-_TAIL_CHARS:])


def is_correct(guess: Optional[str], gold: Optional[str]) -> Optional[bool]:
    """None without gold."""
    if gold is None:
        return None
    if guess is None:
        return False
    if guess.strip() == gold.strip():
        return True
    try:
        return abs(float(guess) - float(gold)) <= 1e-6
    except ValueError:
        return False


@dataclass
class InferenceRecord:
    """Record of one request. The fields up to model have the names of the offline generator."""

    idx: int | str
    budget: int
    question: str
    gold: Optional[str]
    guess: Optional[str]
    correct: Optional[bool]
    completion: str
    gen_tokens: int
    energy_kwh: float
    elapsed_s: float
    avg_watts: float
    timestamp_utc: str
    model: str
    difficulty: Optional[int] = None
    ci_gco2_kwh: Optional[float] = None
    ci_bucket: Optional[int] = None
    seed: int = 0
    budget_tokens: int = 0
    answer_tokens: int = 0
    decoded_tokens_total: int = 0
    n_waits: int = 0
    n_rounds: int = 0
    hit_round_limit: bool = False
    energy_method: str = "none"
    energy_ok: bool = False
    timestamp_end_utc: str = ""
    mean_entropy: Optional[float] = None  # always None, kept for the schema
    prompt_template: str = ""
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {
            "idx": self.idx,
            "budget": int(self.budget),
            "question": self.question,
            "gold": self.gold,
            "guess": self.guess,
            "correct": self.correct,
            "completion": self.completion,
            "gen_tokens": int(self.gen_tokens),
            "energy_kwh": float(self.energy_kwh),
            "elapsed_s": float(self.elapsed_s),
            "avg_watts": float(self.avg_watts),
            "timestamp_utc": self.timestamp_utc,
            "model": self.model,
            "difficulty": self.difficulty,
            "ci_gco2_kwh": self.ci_gco2_kwh,
            "ci_bucket": self.ci_bucket,
            "seed": int(self.seed),
            "budget_tokens": int(self.budget_tokens),
            "answer_tokens": int(self.answer_tokens),
            "decoded_tokens_total": int(self.decoded_tokens_total),
            "n_waits": int(self.n_waits),
            "n_rounds": int(self.n_rounds),
            "hit_round_limit": bool(self.hit_round_limit),
            "energy_method": self.energy_method,
            "energy_ok": bool(self.energy_ok),
            "timestamp_end_utc": self.timestamp_end_utc,
            "mean_entropy": self.mean_entropy,
            "prompt_template": self.prompt_template,
            "schema_version": self.schema_version,
        }


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_existing_ids(path: Path | str) -> tuple[set, int]:
    """idx values in a JSONL file and the number of unreadable lines, which do not count as done."""
    path = Path(path)
    ids: set = set()
    corrupt = 0
    if not path.exists():
        return ids, corrupt
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                corrupt += 1
                continue
            if "idx" in row:
                ids.add(row["idx"])
    return ids, corrupt


def append_record(path: Path | str, record: InferenceRecord) -> None:
    """Appends the record as one line and flushes at once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(record.to_dict()) + "\n")
        fh.flush()


class InferenceService:
    """Answers a request: thinking phase with wait insertion, answer phase, extraction, record."""

    def __init__(
        self,
        backend: GenerationBackend,
        config: Optional[InferenceConfig] = None,
        energy_provider: Optional[EnergyProvider] = None,
    ) -> None:
        self.backend = backend
        self.cfg = config or InferenceConfig()
        self.energy_provider = energy_provider
        configure = getattr(backend, "configure", None)
        if callable(configure):
            configure(self.cfg)

        self._wait_ids = list(backend.encode_text(self.cfg.wait_literal))
        if not self._wait_ids:
            raise ValueError("wait_literal tokenisiert zu einer leeren Sequenz.")
        self._stop_ids = [backend.think_end_id, backend.eos_id]
        self._trigger_ids = [backend.think_end_id] + list(
            backend.encode_text(self.cfg.answer_trigger)
        )

    def answer(
        self, request: InferenceRequest, budget: int
    ) -> tuple[str, InferenceRecord]:
        if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
            raise ValueError(f"budget muss ein positiver int sein, ist {budget!r} (Ä12).")

        seed = seed_for(self.cfg.seed_base, request.request_id)
        self.backend.set_seed(seed)

        system_text = self.cfg.system_template.format(budget=budget)
        prompt_ids = list(self.backend.encode_request(request.question, system_text))

        t_start = _utc_now()
        # measurement window: thinking and answer phase
        with EnergyMeter(self.energy_provider) as meter:
            thinking = generate_with_wait_insertion(
                self.backend,
                prompt_ids,
                budget,
                wait_ids=self._wait_ids,
                stop_ids=self._stop_ids,
                max_rounds=self.cfg.max_rounds,
            )
            answer_input = prompt_ids + thinking.ids + self._trigger_ids
            answer_ids, _stopped, n_dec_answer = self.backend.generate(
                answer_input,
                max_new_tokens=self.cfg.max_answer_tokens,
                stop_ids=[self.backend.eos_id],
            )
        t_end = _utc_now()
        measurement = meter.result
        assert measurement is not None

        thinking_text = self.backend.decode(thinking.ids, skip_special=True)
        trigger_text = self.backend.decode(self._trigger_ids, skip_special=False)
        answer_text = self.backend.decode(answer_ids, skip_special=True)
        completion = thinking_text + trigger_text + answer_text

        guess = extract_guess(answer_text)
        correct = is_correct(guess, request.gold)

        budget_tokens = len(thinking.ids)
        answer_tokens = len(answer_ids)
        record = InferenceRecord(
            idx=request.request_id,
            budget=budget,
            question=request.question,
            gold=request.gold,
            guess=guess,
            correct=correct,
            completion=completion,
            gen_tokens=budget_tokens + answer_tokens,
            energy_kwh=measurement.energy_kwh,
            elapsed_s=measurement.elapsed_s,
            avg_watts=measurement.avg_watts,
            timestamp_utc=t_start,
            model=self.backend.model_name,
            difficulty=request.difficulty,
            ci_gco2_kwh=request.ci_gco2_kwh,
            ci_bucket=request.ci_bucket,
            seed=seed,
            budget_tokens=budget_tokens,
            answer_tokens=answer_tokens,
            decoded_tokens_total=thinking.decoded_tokens + n_dec_answer,
            n_waits=thinking.n_waits,
            n_rounds=thinking.n_rounds,
            hit_round_limit=thinking.hit_round_limit,
            energy_method=measurement.method,
            energy_ok=measurement.ok,
            timestamp_end_utc=t_end,
            prompt_template=self.cfg.system_template,
        )
        if thinking.hit_round_limit:
            logger.warning(
                "Request %s: Rundenlimit (%d) erreicht — Thinking %d/%d Tokens.",
                request.request_id, self.cfg.max_rounds, budget_tokens, budget,
            )
        if not measurement.ok:
            logger.warning(
                "Request %s: keine Energie-Messung (method=%s) — Record trägt energy_ok=False.",
                request.request_id, measurement.method,
            )
        return answer_text, record

    def run_simulation(
        self,
        requests: Iterable[InferenceRequest],
        budget_for: Callable[[InferenceRequest], int],
        jsonl_path: Path | str,
        *,
        resume: bool = True,
    ) -> dict:
        """Answers the requests one after another and appends one record each.

        With resume, requests whose idx is already in jsonl_path are skipped.
        """
        done_ids, corrupt = (set(), 0)
        if resume:
            done_ids, corrupt = read_existing_ids(jsonl_path)
            if corrupt:
                logger.warning(
                    "%d korrupte Zeilen in %s — zählen nicht als erledigt.",
                    corrupt, jsonl_path,
                )
        n_done = n_skipped = n_correct = n_with_gold = 0
        for request in requests:
            if request.request_id in done_ids:
                n_skipped += 1
                continue
            budget = budget_for(request)
            _text, record = self.answer(request, budget=budget)
            append_record(jsonl_path, record)
            n_done += 1
            if record.correct is not None:
                n_with_gold += 1
                if record.correct:
                    n_correct += 1
        summary = {
            "n_done": n_done,
            "n_skipped": n_skipped,
            "n_corrupt_existing": corrupt,
            "n_with_gold": n_with_gold,
            "n_correct": n_correct,
        }
        logger.info("Simulation: %s", summary)
        return summary
