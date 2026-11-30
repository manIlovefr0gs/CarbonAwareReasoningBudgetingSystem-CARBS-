"""Context loader: reads the policy artifact of cab.polgen and picks the budget per request.

Per request it gets the CI from a CI provider, maps it to a bucket and returns
the budget of the cell (difficulty, bucket). cab.polgen is not imported; the
buckets are rebuilt with CIBucketing.from_dict, so offline and online use the
same bucket edges.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Protocol, runtime_checkable

import pandas as pd

from cab.loader.electricity import CIBucketing, CISeries, lookup

__all__ = [
    "CarbonIntensityProvider",
    "HistoricalCIProvider",
    "ConstantCIProvider",
    "LiveCIProvider",
    "ContextLoaderConfig",
    "PolicyView",
    "ContextLoader",
]

SCHEMA_VERSION = "context-loader/1.0"


@runtime_checkable
class CarbonIntensityProvider(Protocol):
    """CI source: current() returns the CI now, at(ts) the CI at a point in time."""

    def at(self, timestamp: Any) -> float: ...

    def current(self) -> float: ...


@dataclass
class HistoricalCIProvider:
    """CI from a loaded CI series. current() needs project_year, onto which the current time is projected."""

    series: CISeries
    project_year: Optional[int] = None

    def at(self, timestamp: Any) -> float:
        return lookup(self.series, timestamp, project_year=self.project_year)

    def current(self) -> float:
        return lookup(self.series, pd.Timestamp.now(tz="UTC"), project_year=self.project_year)


@dataclass
class ConstantCIProvider:
    """Fixed CI value."""

    value: float

    def at(self, timestamp: Any) -> float:
        return self.value

    def current(self) -> float:
        return self.value


class LiveCIProvider:
    """CI from the ElectricityMaps API (endpoints carbon-intensity/latest and /past).

    metric must be the CI metric of the policy ("lca" = lifecycle, "direct" = direct),
    otherwise the CI falls into the wrong buckets. The token comes from token= or
    ELECTRICITYMAPS_API_TOKEN. current() is cached for cache_seconds.
    """

    BASE_URL = "https://api.electricitymaps.com/v3"
    _EF = {"lca": "lifecycle", "direct": "direct"}

    def __init__(self, zone: str = "DE", metric: str = "lca",
                 temporal_granularity: Optional[str] = None,
                 token: Optional[str] = None,
                 cache_seconds: float = 300.0, timeout: float = 10.0):
        import os
        self.token = token or os.environ.get("ELECTRICITYMAPS_API_TOKEN")
        if not self.token:
            raise ValueError(
                "ElectricityMaps-Token fehlt: Umgebungsvariable "
                "ELECTRICITYMAPS_API_TOKEN setzen oder token= übergeben."
            )
        if metric not in self._EF:
            raise ValueError(f"metric muss 'lca' oder 'direct' sein, nicht {metric!r}.")
        self.zone = zone
        self.metric = metric
        self.temporal_granularity = temporal_granularity  # e.g. '5_minutes' or 'hourly'
        self.cache_seconds = cache_seconds
        self.timeout = timeout
        self._cache: Optional[tuple[float, float]] = None  # (ci, time.monotonic() of the fetch)

    def _params(self, extra: Optional[dict] = None) -> dict:
        p = {"zone": self.zone, "emissionFactorType": self._EF[self.metric]}
        if self.temporal_granularity:
            p["temporalGranularity"] = self.temporal_granularity
        if extra:
            p.update(extra)
        return p

    def _get(self, path: str, params: dict) -> dict:
        import urllib.parse
        import urllib.request
        import urllib.error
        url = f"{self.BASE_URL}/{path}?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={
            "auth-token": self.token,
            # Cloudflare blocks the default Python user agent (error 1010)
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
            "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "ignore")[:200]
            raise RuntimeError(
                f"ElectricityMaps-API {exc.code} für Zone '{self.zone}': {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"ElectricityMaps-API nicht erreichbar: {exc.reason}"
            ) from exc

    @staticmethod
    def _extract(data: dict) -> float:
        ci = data.get("carbonIntensity")
        if ci is None:
            raise RuntimeError(f"Antwort ohne 'carbonIntensity': {data}")
        return float(ci)

    def current(self) -> float:
        import time
        now = time.monotonic()
        if self._cache is not None and (now - self._cache[1]) < self.cache_seconds:
            return self._cache[0]
        ci = self._extract(self._get("carbon-intensity/latest", self._params()))
        self._cache = (ci, now)
        return ci

    def at(self, timestamp: Any) -> float:
        if timestamp is None:
            return self.current()
        ts = pd.to_datetime(timestamp, utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
        return self._extract(
            self._get("carbon-intensity/past", self._params({"datetime": ts}))
        )


@dataclass(frozen=True)
class ContextLoaderConfig:
    on_ci_error: Literal["raise", "fallback"] = "raise"  # what to do if the CI cannot be read
    fallback_budget: Optional[int] = None  # needed with on_ci_error="fallback"
    strict_schema: bool = False  # unknown schema_version: raise instead of warn
    expected_schema_prefix: str = "policy/"

    def __post_init__(self) -> None:
        if self.on_ci_error == "fallback" and self.fallback_budget is None:
            raise ValueError("on_ci_error='fallback' braucht fallback_budget.")


@dataclass(frozen=True)
class PolicyView:
    """The parts of the policy artifact needed online."""

    buckets: CIBucketing
    difficulty_contract: dict[str, Any]
    cells: dict[tuple[int, int], int]  # (difficulty, ci_bucket) -> budget
    cell_meta: dict[tuple[int, int], dict[str, Any]]  # other fields of the cell
    schema_version: str
    created_utc: str

    @property
    def n_levels(self) -> int:
        n = self.difficulty_contract.get("n_levels")
        if n:
            return int(n)
        return max((d for d, _ in self.cells), default=0)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PolicyView":
        for key in ("ci_buckets", "cells"):
            if key not in d:
                raise ValueError(f"Policy-Artefakt unvollständig: '{key}' fehlt.")
        buckets = CIBucketing.from_dict(d["ci_buckets"])
        cells: dict[tuple[int, int], int] = {}
        meta: dict[tuple[int, int], dict[str, Any]] = {}
        for row in d["cells"]:
            try:
                k = (int(row["difficulty"]), int(row["ci_bucket"]))
            except (KeyError, TypeError) as exc:
                raise ValueError(
                    "Policy-Zelle braucht 'difficulty', 'ci_bucket', 'budget'."
                ) from exc
            cells[k] = int(row["budget"])
            meta[k] = {kk: vv for kk, vv in row.items()
                       if kk not in ("difficulty", "ci_bucket", "budget")}
        if not cells:
            raise ValueError("Policy-Artefakt enthält keine Zellen.")
        return cls(
            buckets=buckets,
            difficulty_contract=d.get("difficulty_contract") or {},
            cells=cells,
            cell_meta=meta,
            schema_version=str(d.get("schema_version", "unknown")),
            created_utc=str(d.get("created_utc", "unknown")),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "PolicyView":
        with open(path) as f:
            return cls.from_dict(json.load(f))


class ContextLoader:
    """Policy plus CI provider: returns the budget for a request."""

    def __init__(
        self,
        policy: PolicyView,
        ci_provider: CarbonIntensityProvider,
        config: Optional[ContextLoaderConfig] = None,
    ):
        self.policy = policy
        self.ci = ci_provider
        self.cfg = config or ContextLoaderConfig()
        self._check_schema()

    @classmethod
    def from_artifact(
        cls,
        policy_path: str | Path,
        ci_provider: CarbonIntensityProvider,
        config: Optional[ContextLoaderConfig] = None,
    ) -> "ContextLoader":
        return cls(PolicyView.from_json(policy_path), ci_provider, config)

    def budget_for(self, difficulty: int, ci_value: float) -> int:
        """Budget of the cell (difficulty, bucket of ci_value)."""
        levels = sorted({d for d, _ in self.policy.cells})
        if int(difficulty) not in levels:
            raise ValueError(
                f"difficulty={difficulty} nicht in der Policy (vorhandene Level: {levels})."
            )
        bucket = self.policy.buckets.assign(float(ci_value))
        key = (int(difficulty), bucket)
        if key not in self.policy.cells:
            avail = sorted({c for _, c in self.policy.cells})
            raise KeyError(
                f"Keine Policy-Zelle für difficulty={difficulty}, ci_bucket={bucket} "
                f"(CI={ci_value:.1f}). Vorhandene CI-Buckets: {avail}."
            )
        return self.policy.cells[key]

    def budget_for_request(self, request: Any) -> int:
        """Budget for a request: CI at its timestamp (timestamp or timestamp_utc), else current()."""
        difficulty = int(self._get_attr(request, "difficulty", required=True))
        ts = self._get_attr(request, "timestamp") or self._get_attr(request, "timestamp_utc")
        try:
            ci_value = self.ci.at(ts) if ts is not None else self.ci.current()
        except Exception as exc:
            if self.cfg.on_ci_error == "fallback":
                warnings.warn(
                    f"CI-Lookup fehlgeschlagen ({exc}); Fallback-Budget "
                    f"{self.cfg.fallback_budget}.",
                    stacklevel=2,
                )
                return int(self.cfg.fallback_budget)
            raise
        return self.budget_for(difficulty, ci_value)

    def as_callable(self) -> Callable[[Any], int]:
        """The budget_for callable for InferenceService.run_simulation."""
        return self.budget_for_request

    def explain(self, difficulty: int, ci_value: float) -> dict[str, Any]:
        """Bucket, bucket range and budget of one decision."""
        bucket = self.policy.buckets.assign(float(ci_value))
        budget = self.budget_for(difficulty, ci_value)
        lo, hi = self.policy.buckets.edges[bucket], self.policy.buckets.edges[bucket + 1]
        return {
            "difficulty": int(difficulty),
            "ci_value": float(ci_value),
            "ci_bucket": bucket,
            "ci_bucket_range": [round(lo, 1), round(hi, 1)],
            "ci_representative": round(self.policy.buckets.representatives[bucket], 1),
            "budget": budget,
            "expected": self.policy.cell_meta.get((int(difficulty), bucket), {}),
        }

    def as_matrix(self) -> pd.DataFrame:
        """The budgets as a table: rows CI bucket, columns difficulty."""
        rows = [{"ci_bucket": c, "difficulty": d, "budget": b}
                for (d, c), b in self.policy.cells.items()]
        return (pd.DataFrame(rows)
                .pivot(index="ci_bucket", columns="difficulty", values="budget")
                .sort_index())

    def _check_schema(self) -> None:
        v = self.policy.schema_version
        ok = v.startswith(self.cfg.expected_schema_prefix)
        if not ok:
            msg = (f"Policy-Artefakt-Schema '{v}' passt nicht zum erwarteten Präfix "
                   f"'{self.cfg.expected_schema_prefix}'.")
            if self.cfg.strict_schema:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=3)

    @staticmethod
    def _get_attr(request: Any, name: str, *, required: bool = False) -> Any:
        if isinstance(request, dict):
            val = request.get(name)
        else:
            val = getattr(request, name, None)
        if required and val is None:
            raise AttributeError(f"Request braucht das Attribut '{name}'.")
        return val