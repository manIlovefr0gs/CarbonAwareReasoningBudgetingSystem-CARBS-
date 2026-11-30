"""Question universe: load datasets, build the split, manage items.jsonl"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .config import Config, ConfigError

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")   # control characters except \n


@dataclass(frozen=True)
class Item:
    sample_id: str
    dataset: str
    idx: int
    level: int
    split: str
    question: str
    gold: str


def parse_gold(text: str, fmt: str) -> str:
    if fmt == "gsm8k":
        if "####" not in text:
            raise ConfigError(f"GSM8K-Gold ohne '####': {text[:60]!r}")
        text = text.rsplit("####", 1)[1].replace(",", "")
    return text.strip()


def _key(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()


def select_test_ids(rows: list[tuple[str, int]], fraction: float, seed: int) -> set[str]:
    """Stratified test selection: largest-remainder allocation to levels, selection by hash rank."""
    by_level: dict[int, list[str]] = {}
    for sample_id, level in rows:
        by_level.setdefault(level, []).append(sample_id)
    n, n_test = len(rows), int(len(rows) * fraction + 0.5)
    take = {lv: len(ids) * n_test // n for lv, ids in by_level.items()}
    remainder = {lv: len(ids) * n_test % n for lv, ids in by_level.items()}
    for lv in sorted(by_level, key=lambda lv: (-remainder[lv], lv))[: n_test - sum(take.values())]:
        take[lv] += 1
    return {sid for lv, ids in by_level.items()
            for sid in sorted(ids, key=lambda s: _key(seed, s))[: take[lv]]}


def load_items(cfg: Config) -> list[Item]:
    from datasets import load_dataset   # heavy import only when needed

    items: list[Item] = []
    errors: list[str] = []
    for d in cfg.datasets:
        ds = load_dataset(d.hf_path, d.hf_config or None, split=d.hf_split, revision=d.revision)
        needed = [d.question_field, d.answer_field, *(f for f in (d.id_field, d.level_field) if f)]
        missing = [f for f in needed if f not in ds.column_names]
        if missing:
            raise ConfigError(f"{d.name}: Felder {missing} fehlen (vorhanden: {ds.column_names})")
        if d.n_items > len(ds):
            raise ConfigError(f"{d.name}: n_items={d.n_items} > Umfang {len(ds)}")
        rows = []
        for i in range(d.n_items):
            r = ds[i]
            sid = d.id_prefix + (str(r[d.id_field]) if d.id_field else f"{d.name}-{i}")
            question = r[d.question_field]
            gold = parse_gold(str(r[d.answer_field]), d.gold_format)
            if _CONTROL.search(question):
                errors.append(f"{sid}: Steuerzeichen im Fragetext")
            if not gold:
                errors.append(f"{sid}: leeres Gold")
            level = int(r[d.level_field]) if d.level_field else d.level
            rows.append(Item(sid, d.name, i, level, d.split, question, gold))
        if d.split == "stratified":
            test = select_test_ids([(it.sample_id, it.level) for it in rows],
                                   cfg.split.test_fraction, cfg.split.seed)
            rows = [replace(it, split="test" if it.sample_id in test else "train") for it in rows]
        items.extend(rows)
    if len({it.sample_id for it in items}) != len(items):
        errors.append("sample_id ist über die Datensätze nicht eindeutig")
    if errors:
        raise ConfigError("Datenprüfung fehlgeschlagen:\n  - " + "\n  - ".join(errors[:20]))
    return items


def sync_items(path: Path, items: list[Item]) -> str:
    """Write items.jsonl once; an existing file must be identical. Returns the hash."""
    text = "".join(json.dumps(asdict(it), ensure_ascii=False, sort_keys=True) + "\n" for it in items)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ConfigError(f"{path} weicht von den konfigurierten Daten ab – anderen output_dir wählen.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    return hashlib.sha256(text.encode()).hexdigest()


def run_order(items: list[Item], seed: int) -> list[Item]:
    """Fixed, shuffled order across all datasets – the same for all models and runs."""
    return sorted(items, key=lambda it: _key(seed, "order|" + it.sample_id))


def split_even(seq: list, size: int) -> list[list]:
    """Split into round(len/size) blocks of nearly equal size (at least one)."""
    if not seq:
        return []
    n = max(1, int(len(seq) / size + 0.5))
    base, extra = divmod(len(seq), n)
    out, start = [], 0
    for j in range(n):
        stop = start + base + (j < extra)
        out.append(seq[start:stop])
        start = stop
    return out
