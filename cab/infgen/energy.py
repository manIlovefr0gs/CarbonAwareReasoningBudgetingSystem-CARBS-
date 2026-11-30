"""GPU energy: NVML counter, idle measurement, steady-state phase measurement """
from __future__ import annotations

import asyncio
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass

import pynvml

from .config import EnergyCfg
from .store import utc_now


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else value


class GpuMeter:
    """Sum the NVML energy counter over the configured GPUs (NVML indices, not CUDA order)."""

    def __init__(self, indices: list[int]):
        pynvml.nvmlInit()
        self.indices = list(indices)
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.indices]
        try:
            self.energy_j()
        except pynvml.NVMLError as e:
            raise RuntimeError(f"NVML-Energiezähler nicht verfügbar: {e}") from e

    def energy_j(self) -> float:
        return sum(pynvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self.handles) / 1e3

    def power_w(self) -> float:
        return sum(pynvml.nvmlDeviceGetPowerUsage(h) for h in self.handles) / 1e3

    def busy_pids(self) -> list[int]:
        return [p.pid for h in self.handles for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)]

    def describe(self) -> dict:
        cuda = pynvml.nvmlSystemGetCudaDriverVersion()
        return {
            "nvidia_driver": _text(pynvml.nvmlSystemGetDriverVersion()),
            "cuda_driver": f"{cuda // 1000}.{cuda % 1000 // 10}",
            "gpus": [{"index": i,
                      "name": _text(pynvml.nvmlDeviceGetName(h)),
                      "memory_total_mib": pynvml.nvmlDeviceGetMemoryInfo(h).total // 2**20,
                      "power_limit_w": pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1e3,
                      "persistence_mode": bool(pynvml.nvmlDeviceGetPersistenceMode(h))}
                     for i, h in zip(self.indices, self.handles)],
        }

    def close(self) -> None:
        pynvml.nvmlShutdown()


async def await_exclusive(meter: GpuMeter, timeout_s: float = 120.0) -> None:
    """Wait until no compute process runs on the GPUs any more (e.g. after engine shutdown)."""
    deadline = time.monotonic() + timeout_s
    while pids := meter.busy_pids():
        if time.monotonic() > deadline:
            raise RuntimeError(f"GPU nicht exklusiv, laufende Prozesse: {pids}")
        await asyncio.sleep(2.0)


async def measure_idle(meter: GpuMeter, cfg: EnergyCfg) -> dict:
    """Wait for stable power (band/duration, at most the timeout), then measure with the energy counter."""
    samples: deque[tuple[float, float]] = deque()
    start, stable = time.monotonic(), False
    while time.monotonic() - start < cfg.stable_timeout_s:
        now = time.monotonic()
        samples.append((now, meter.power_w()))
        while now - samples[0][0] > cfg.stable_seconds:
            samples.popleft()
        powers = [p for _, p in samples]
        if now - start >= cfg.stable_seconds and max(powers) - min(powers) <= cfg.stable_band_w:
            stable = True
            break
        await asyncio.sleep(1.0)
    e0, t0 = meter.energy_j(), time.monotonic()
    await asyncio.sleep(cfg.idle_seconds)
    e1, t1 = meter.energy_j(), time.monotonic()
    return {"power_w": (e1 - e0) / (t1 - t0), "seconds": t1 - t0, "stable": stable}


@dataclass(frozen=True)
class _Mark:
    t: float
    e: float
    tokens: int


class PhaseMeter:
    """Measure one phase of a window, in total and in steady state.

    Steady state = from "capacity tasks have received their first token" to "no task is waiting any more".
    At most `capacity` tasks run at the same time.
    """

    def __init__(self, meter, capacity: int, n_tasks: int):
        self.meter, self.capacity, self.n_tasks = meter, capacity, n_tasks
        self.sem = asyncio.Semaphore(capacity)
        self.tokens = self.started = self.first_seen = 0
        self.sat: _Mark | None = None
        self.drained: _Mark | None = None
        self.utc = utc_now()
        self.start = self._mark()

    def _mark(self) -> _Mark:
        return _Mark(time.monotonic(), self.meter.energy_j(), self.tokens)

    @asynccontextmanager
    async def slot(self):
        """Take a slot and yield the token counter of this task."""
        async with self.sem:
            self.started += 1
            if self.drained is None and self.started == self.n_tasks:
                self.drained = self._mark()
            first = True

            def count(n: int) -> None:
                nonlocal first
                self.tokens += n
                if first and n:
                    first = False
                    self.first_seen += 1
                    if self.sat is None and self.first_seen == self.capacity:
                        self.sat = self._mark()

            yield count

    def finish(self, window_id: str, phase: str, budget: int | None, preemptions: int | None) -> dict:
        end = self._mark()
        sat, drained = self.sat, self.drained
        steady = bool(sat and drained and drained.t > sat.t and drained.tokens > sat.tokens)
        a, b = (sat, drained) if steady else (self.start, end)
        tokens = b.tokens - a.tokens
        return {
            "window_id": window_id, "phase": phase, "budget": budget, "n_requests": self.n_tasks,
            "t_start_utc": self.utc,
            "duration_s": end.t - self.start.t,
            "energy_j": end.e - self.start.e,
            "tokens_out": end.tokens - self.start.tokens,
            "steady": steady,
            "steady_duration_s": b.t - a.t if steady else 0.0,
            "steady_energy_j": b.e - a.e if steady else 0.0,
            "steady_tokens_out": tokens if steady else 0,
            "j_per_token": (b.e - a.e) / tokens if tokens else 0.0,
            "preemptions": preemptions,
        }
