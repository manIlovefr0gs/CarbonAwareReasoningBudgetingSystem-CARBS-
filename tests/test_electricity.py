"""CI trace: column choice, cleaning, buckets, statistics, lookup."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from cab.loader import electricity as el
from fixtures import write_ci_csv

HEADER = ("Datetime (UTC),Zone Name,Carbon Intensity gCO₂eq/kWh (direct),"
          "Carbon Intensity gCO₂eq/kWh (LCA),Data Estimated")


def _csv(tmp_path, rows, header=HEADER):
    path = tmp_path / "ci.csv"
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_metric_column_without_fallback(tmp_path):
    path = _csv(tmp_path, ["2024-01-01 00:00:00,DE,300,false"],
                header="Datetime (UTC),Zone Name,Carbon Intensity gCO₂eq/kWh (direct),Data Estimated")
    with pytest.raises(el.CIError, match="vorhandene Spalten"):
        el.load_series(path, "lca")                       # before: silently direct
    assert el.load_series(path, "direct").ci.tolist() == [300.0]


def test_cleaning_and_counts(tmp_path):
    path = _csv(tmp_path, ["2024-01-01 02:00:00,DE,200,250,true",
                           "2024-01-01 00:00:00,DE,100,150,false",
                           "2024-01-01 00:00:00,DE,999,999,yes",      # duplicate: the first row applies
                           "2024-01-01 01:00:00,DE,,,0",              # NaN: dropped → gap
                           "2024-01-01 04:00:00,DE,300,350,1"])
    s = el.load_series(path, "lca")
    assert s.ci.tolist() == [150.0, 250.0, 350.0] and s.df.datetime.is_monotonic_increasing
    assert (s.n_gaps, s.n_estimated, s.zone) == (2, 3, "DE")
    assert s.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert s.info()["start"].startswith("2024-01-01 00:00:00")


def test_quantile_buckets_and_assign(ci_csv, tmp_path):
    s = el.load_series(ci_csv, "lca")
    b = el.quantile_buckets(s, 10, "mean")
    assert np.all(np.diff(b.edges) > 0) and sum(b.counts) == s.n_hours
    assert all(lo <= r <= hi for lo, hi, r in zip(b.edges[:-1], b.edges[1:], b.representatives))
    assert b.assign(b.edges[3]) == 3 and b.assign(b.edges[-1]) == 9
    assert b.assign(b.edges[0] - 1) == 0 and b.assign(b.edges[-1] + 1) == 9
    vals = np.random.default_rng(0).uniform(100, 700, 500)
    assert b.assign_many(vals).tolist() == [b.assign(v) for v in vals]
    assert el.CIBucketing.from_dict(b.to_dict()) == b
    assert el.quantile_buckets(s, 10, "median").representatives != b.representatives
    flat = el.load_series(_csv(tmp_path, [f"2024-01-01 0{h}:00:00,DE,300,300,false" for h in range(5)]), "lca")
    with pytest.raises(el.CIError, match="strikt"):
        el.quantile_buckets(flat, 2, "mean")


def test_bucket_stats(ci_csv):
    s = el.load_series(ci_csv, "lca")
    b = el.quantile_buckets(s, 10, "mean")
    shares, means = el.bucket_stats(b, s.ci)
    idx = b.assign_many(s.ci)
    assert shares.sum() == pytest.approx(1.0)
    assert np.allclose(means, [s.ci[idx == k].mean() for k in range(10)])
    assert np.allclose(means, b.representatives)            # representative = mean in the same year
    low = s.ci[s.ci < b.edges[1]]
    shares, means = el.bucket_stats(b, low)
    assert shares[0] == 1.0 and np.isnan(means[1:]).all()


def test_lookup(ci_csv, tmp_path):
    s = el.load_series(ci_csv, "lca")
    at = s.df.set_index("datetime")["ci_gco2_kwh"]
    assert el.lookup(s, "2024-03-01T10:30:00Z") == at[pd.Timestamp("2024-03-01 10:00", tz="UTC")]
    assert el.lookup(s, "2024-12-31T23:59:00Z") == s.ci[-1]
    for ts in ("2023-12-31T23:59:00Z", "2025-01-01T00:00:00Z"):
        with pytest.raises(el.CIError):
            el.lookup(s, ts)
    assert el.lookup(s, "2026-03-01T10:30:00Z", project_year=2024) == el.lookup(s, "2024-03-01T10:30:00Z")
    s25 = el.load_series(write_ci_csv(tmp_path / "ci25.csv", year=2025), "lca")
    assert el.lookup(s25, "2024-02-29T12:00:00Z", project_year=2025) == el.lookup(s25, "2025-02-28T12:00:00Z")
