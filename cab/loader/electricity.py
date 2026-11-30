"""Reads the CI series (ElectricityMaps CSV), splits it into quantile buckets and looks up CI values.

CIBucketing is stored in the policy artifact, so the policy generator, the evaluation and the
online service assign CI values to the same buckets.
"""
from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMA_VERSION = "ci-loader/1.0"          # dict format of CIBucketing
METRICS = ("lca", "direct")
REPRESENTATIVES = ("mean", "median")
_COL_DATETIME, _COL_ESTIMATED, _COL_ZONE = "Datetime (UTC)", "Data Estimated", "Zone Name"


class CIError(ValueError):
    """The CI file does not match the request."""


@dataclass(frozen=True)
class CISeries:
    """Cleaned hourly CI series with its provenance."""

    df: pd.DataFrame        # datetime (UTC), ci_gco2_kwh; sorted, without duplicates and NaN
    metric: str
    zone: str
    n_estimated: int        # rows marked as estimated
    n_gaps: int             # missing hours, not filled
    path: str
    sha256: str

    @property
    def ci(self) -> np.ndarray:
        return self.df["ci_gco2_kwh"].to_numpy(float)

    @property
    def n_hours(self) -> int:
        return len(self.df)

    def info(self) -> dict[str, Any]:
        """Provenance for artifacts and reports."""
        dt = self.df["datetime"]
        return {"sha256": self.sha256, "zone": self.zone, "metric": self.metric,
                "start": str(dt.iloc[0]), "end": str(dt.iloc[-1]), "n_hours": self.n_hours,
                "n_estimated": self.n_estimated, "n_gaps": self.n_gaps}


@dataclass(frozen=True)
class CIBucketing:
    """Discretization of the CI axis; stored in the policy artifact."""

    edges: list[float]              # k+1 strictly increasing edges
    representatives: list[float]    # k representatives (mean or median per bucket)
    counts: list[int]               # hours per bucket
    strategy: str
    metric: str

    @property
    def n_buckets(self) -> int:
        return len(self.representatives)

    def assign(self, ci_value: float) -> int:
        """Bucket of a CI value: intervals [e_i, e_{i+1}), the last one closed, values outside clipped."""
        idx = int(np.digitize(ci_value, self.edges, right=False)) - 1
        return max(0, min(idx, self.n_buckets - 1))

    def assign_many(self, ci_values: np.ndarray) -> np.ndarray:
        idx = np.digitize(np.asarray(ci_values, dtype=float), self.edges, right=False) - 1
        return np.clip(idx, 0, self.n_buckets - 1)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "edges": list(self.edges),
                "representatives": list(self.representatives), "counts": list(self.counts),
                "strategy": self.strategy, "metric": self.metric}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CIBucketing:
        reps = [float(r) for r in d["representatives"]]
        return cls(edges=[float(e) for e in d["edges"]], representatives=reps,
                   counts=[int(c) for c in d.get("counts", [])] or [0] * len(reps),
                   strategy=str(d.get("strategy", "unknown")), metric=str(d.get("metric", "unknown")))


def load_series(csv: Path | str, metric: str) -> CISeries:
    """Cleaned hourly series of the metric from an ElectricityMaps CSV."""
    if metric not in METRICS:
        raise CIError(f"metric ∈ {METRICS}, nicht {metric!r}")
    path = Path(csv)
    raw = pd.read_csv(path)
    if _COL_DATETIME not in raw.columns:
        raise CIError(f"{path}: Spalte {_COL_DATETIME!r} fehlt")
    label = "life cycle" if metric == "lca" else metric
    hits = [c for c in raw.columns
            if "carbon" in c.lower() and (metric in c.lower() or label in c.lower())]
    if len(hits) != 1:
        raise CIError(f"{path}: keine eindeutige CI-Spalte für metric={metric!r}; "
                      f"vorhandene Spalten: {list(raw.columns)}")
    raw = raw.rename(columns={c: name for c in raw.columns for name in (_COL_ESTIMATED, _COL_ZONE)
                              if c.lower() == name.lower()})     # ElectricityMaps writes "Zone name"
    estimated = _coerce_bool(raw[_COL_ESTIMATED]) if _COL_ESTIMATED in raw.columns else pd.Series(False, index=raw.index)

    df = raw[[_COL_DATETIME, hits[0]]].copy()
    df.columns = ["datetime", "ci_gco2_kwh"]
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df["ci_gco2_kwh"] = pd.to_numeric(df["ci_gco2_kwh"], errors="coerce")
    df = (df.dropna(subset=["ci_gco2_kwh", "datetime"]).drop_duplicates(subset=["datetime"])
            .sort_values("datetime").reset_index(drop=True))
    if df.empty:
        raise CIError(f"{path}: CI-Reihe ist nach der Bereinigung leer")
    zone = str(raw[_COL_ZONE].iloc[0]) if _COL_ZONE in raw.columns else "unknown"
    return CISeries(df=df, metric=metric, zone=zone, n_estimated=int(estimated.sum()),
                    n_gaps=_count_gaps(df["datetime"]), path=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def quantile_buckets(series: CISeries, n_buckets: int, representative: str) -> CIBucketing:
    """Quantile edges; representative and hour count use the same assignment as assign()."""
    if n_buckets < 1 or representative not in REPRESENTATIVES:
        raise CIError(f"n_buckets ≥ 1 und representative ∈ {REPRESENTATIVES} nötig")
    ci = series.ci
    edges = [float(e) for e in np.quantile(ci, np.linspace(0, 1, n_buckets + 1))]
    if not np.all(np.diff(edges) > 0):
        raise CIError(f"Bucket-Kanten nicht strikt steigend: {edges}; weniger Buckets wählen")
    idx = np.clip(np.digitize(ci, edges, right=False) - 1, 0, n_buckets - 1)
    reps, counts = [], []
    for b in range(n_buckets):
        vals = ci[idx == b]
        counts.append(int(vals.size))
        if vals.size == 0:
            reps.append(float((edges[b] + edges[b + 1]) / 2))
        else:
            reps.append(float(np.median(vals) if representative == "median" else np.mean(vals)))
    if 0 in counts:
        warnings.warn("Mindestens ein CI-Bucket ist leer; Repräsentant = Intervallmitte.", stacklevel=2)
    return CIBucketing(edges, reps, counts, "quantile", series.metric)


def bucket_stats(buckets: CIBucketing, ci: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share of hours and mean CI per bucket for a set of hours (empty bucket: 0 and NaN)."""
    ci = np.asarray(ci, dtype=float)
    if ci.size == 0:
        raise CIError("bucket_stats: keine Stunden")
    idx = buckets.assign_many(ci)
    hours = np.bincount(idx, minlength=buckets.n_buckets)
    sums = np.bincount(idx, weights=ci, minlength=buckets.n_buckets)
    means = np.full(buckets.n_buckets, np.nan)
    np.divide(sums, hours, out=means, where=hours > 0)
    return hours / ci.size, means


def lookup(series: CISeries, timestamp: Any, *, project_year: int | None = None) -> float:
    """CI of the hour that applies at timestamp; valid from the first hour to the end + 1 h.

    project_year first moves the timestamp into this calendar year (replay); February 29
    becomes February 28 in non-leap years.
    """
    ts = pd.to_datetime(timestamp, utc=True)
    if project_year is not None:
        ts = _project_year(ts, project_year)
    dt = series.df["datetime"]
    if ts < dt.iloc[0] or ts >= dt.iloc[-1] + pd.Timedelta(hours=1):
        raise CIError(f"Zeitstempel {ts} außerhalb der CI-Reihe [{dt.iloc[0]}, {dt.iloc[-1]} + 1 h)")
    return float(series.df["ci_gco2_kwh"].iloc[int(dt.searchsorted(ts, side="right")) - 1])


def _coerce_bool(s: pd.Series) -> pd.Series:
    """Estimated flag from bool, 0/1 or text such as 'true'/'yes'."""
    if s.dtype == bool:
        return s
    return s.map(lambda v: str(v).strip().lower() in {"true", "1", "1.0", "yes", "y", "t"})


def _count_gaps(dt: pd.Series) -> int:
    if len(dt) < 2:
        return 0
    span = int((dt.iloc[-1] - dt.iloc[0]).total_seconds() // 3600) + 1
    return max(0, span - len(dt))


def _project_year(ts: pd.Timestamp, year: int) -> pd.Timestamp:
    try:
        return ts.replace(year=year)
    except ValueError:                  # February 29 in a non-leap year
        return ts.replace(year=year, day=28)