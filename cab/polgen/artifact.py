"""Build and write the policy artifact."""
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA_VERSION = "policy/2.1"


class OutputError(Exception):
    pass


def build(kind, cells, buckets, levels, operating_point, frontier_table, provenance):
    frontier = {}
    for level, t in frontier_table.groupby("level"):
        frontier[str(level)] = t.drop(columns="level").to_dict("records")
    doc = {
        "schema_version": SCHEMA_VERSION,
        "policy_id": policy_id(buckets.edges, cells),
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ci_buckets": buckets.to_dict(),
        "difficulty_contract": {"strategy": "native_level", "n_levels": max(levels),
                                "levels_present": sorted(levels)},
        "operating_point": operating_point,
        "cells": cells,
        "frontier": frontier,
        "provenance": provenance,
    }
    return clean(doc)


def policy_id(edges, cells):
    """Hash over bucket edges and budget per cell: same policy, same ID."""
    table = sorted([c["difficulty"], c["ci_bucket"], c["budget"]] for c in cells)
    core = {"edges": [float(e) for e in edges], "cells": table}
    return hashlib.sha256(json.dumps(core).encode()).hexdigest()[:12]


def provenance(cfg_hash, config, info, grid_hash, by_level, budgets, carbon):
    """Provenance; the fingerprint combines config, measurement, questions, data read and CI file."""
    parts = [cfg_hash, info["measurement_hash"], info["items_sha256"], grid_hash, carbon["sha256"]]
    return {
        "fingerprint": hashlib.sha256("|".join(parts).encode()).hexdigest()[:16],
        "config_hash": cfg_hash,
        "config": config,
        "model": {"name": info["model"], "hf_id": info["hf_id"], "revision": info["revision"]},
        "data": {"split": "train", "measurement_hash": info["measurement_hash"],
                 "items_sha256": info["items_sha256"], "grid_sha256": grid_hash,
                 "questions_by_level": {str(d): n for d, n in by_level.items()}, "budgets": budgets},
        "carbon": carbon,
    }


def guard(model_dir, fingerprint):
    """Abort if the folder holds artifacts from a different run."""
    path = Path(model_dir) / "policy.json"
    if not path.exists():
        return
    old = json.loads(path.read_text(encoding="utf-8")).get("provenance", {}).get("fingerprint")
    if old != fingerprint:
        raise OutputError(f"{model_dir} enthält Artefakte aus einem anderen Lauf (Config, Daten oder "
                          f"CI-Datei geändert) – anderen output_dir wählen.")


def write_json(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def clean(obj):
    """For JSON: NumPy numbers become Python numbers, NaN and infinity become null."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj
