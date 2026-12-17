"""Read/write files, resume, meta.json"""
from __future__ import annotations

import json
import os
from array import array
from datetime import datetime, timezone
from pathlib import Path

PENDING = "pending.json"
WINDOWS = "windows.jsonl"
META = "meta.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL; a truncated last line (write was interrupted) is skipped."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return rows


def append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    _repair_tail(path)
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        f.flush()
        os.fsync(f.fileno())


def _repair_tail(path: Path) -> None:
    """Remove an incomplete last line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.seek(0)
            f.truncate(f.read().rfind(b"\n") + 1)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_file(model_dir: Path, dataset: str, budget: int | None, seed: int) -> Path:
    name = f"WAIT_budget{budget}.jsonl" if budget is not None else f"Baseline_seed{seed}.jsonl"
    return model_dir / dataset / name


def trace_file(model_dir: Path, dataset: str, budget: int) -> Path:
    """Thinking traces forced to `budget`, as token IDs – the source of every smaller budget in a sweep."""
    return model_dir / dataset / f"TRACE_budget{budget}.jsonl"


def append_traces(model_dir: Path, rows: list[dict]) -> None:
    by_file: dict[Path, list[dict]] = {}
    for r in rows:
        by_file.setdefault(trace_file(model_dir, r["dataset"], r["budget"]), []).append(r)
    for path, part in by_file.items():
        append_jsonl(path, part)


def read_traces(model_dir: Path, datasets: list[str], budget: int) -> dict[str, tuple[array, str]]:
    """Per question the token IDs and the stop reason of its trace.

    Read line by line and kept as compact arrays, because a trace file holds millions of tokens.
    A truncated last line (the write was interrupted) is skipped, as in read_jsonl; that question
    is then traced again.
    """
    traces: dict[str, tuple[array, str]] = {}
    for dataset in datasets:
        path = trace_file(model_dir, dataset, budget)
        if not path.exists():
            continue
        broken: json.JSONDecodeError | None = None
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                if broken is not None:
                    raise broken                    # a damaged line that is not the last one
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as e:
                    broken = e
                    continue
                traces[r["sample_id"]] = (array("i", r["tokens"]), r["stop_reason"])
    return traces


def window_tag(budget: int | None) -> str:
    return f"b{budget}" if budget is not None else "natural"


def done_ids(model_dir: Path, datasets: list[str], budget: int | None, seed: int) -> set[str]:
    return {r["sample_id"] for d in datasets for r in read_jsonl(run_file(model_dir, d, budget, seed))}


def next_window_index(model_dir: Path, budget: int | None) -> int:
    prefix = window_tag(budget) + "-w"
    used = [int(r["window_id"][len(prefix):]) for r in read_jsonl(model_dir / WINDOWS)
            if r["window_id"].startswith(prefix)]
    return max(used, default=0) + 1


def commit_window(model_dir: Path, seed: int, window_rows: list[dict], records: list[dict]) -> None:
    """Write a window consistently: journal → records → window rows → delete journal."""
    write_json(model_dir / PENDING, {"seed": seed, "windows": window_rows, "records": records})
    replay_pending(model_dir)


def replay_pending(model_dir: Path) -> None:
    """Complete an interrupted write (idempotent)."""
    journal = model_dir / PENDING
    if not journal.exists():
        return
    j = json.loads(journal.read_text(encoding="utf-8"))
    by_file: dict[Path, list[dict]] = {}
    for r in j["records"]:
        by_file.setdefault(run_file(model_dir, r["dataset"], r["budget"], j["seed"]), []).append(r)
    for path, rows in by_file.items():
        have = {r["sample_id"] for r in read_jsonl(path)}
        append_jsonl(path, [r for r in rows if r["sample_id"] not in have])
    have = {(w["window_id"], w["phase"]) for w in read_jsonl(model_dir / WINDOWS)}
    append_jsonl(model_dir / WINDOWS, [w for w in j["windows"] if (w["window_id"], w["phase"]) not in have])
    journal.unlink()


def _canon(value):
    return json.loads(json.dumps(value))


class Meta:
    """meta.json of a model folder: header values (fixed across sessions) plus the list of sessions."""

    FIXED = ("schema_version", "measurement_hash", "items_sha256", "model", "versions", "system")

    def __init__(self, path: Path, data: dict):
        self.path, self.data = path, data

    @classmethod
    def open(cls, model_dir: Path, header: dict) -> Meta:
        path = model_dir / META
        header = _canon(header)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in cls.FIXED:
                if data.get(key) != header.get(key):
                    raise RuntimeError(f"{path}: '{key}' weicht vom aktuellen Lauf ab – anderen output_dir wählen.")
        else:
            data = {**header, "sessions": []}
        data["sessions"].append({"started_utc": utc_now(), "finished_utc": None, "idle": {}})
        meta = cls(path, data)
        meta.save()
        return meta

    @property
    def session(self) -> dict:
        return self.data["sessions"][-1]

    def ensure(self, key: str, value) -> None:
        """Set a header value the first time and check it in later sessions."""
        value = _canon(value)
        if key in self.data and self.data[key] != value:
            raise RuntimeError(f"{self.path}: '{key}' weicht ab – anderen output_dir wählen.")
        self.data[key] = value
        self.save()

    def set_idle(self, name: str, value: dict) -> None:
        self.session["idle"][name] = value
        self.save()

    def finish(self) -> None:
        self.session["finished_utc"] = utc_now()
        self.save()

    def save(self) -> None:
        write_json(self.path, self.data)
