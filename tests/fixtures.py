"""Made-up test data in the format of the inference generator and of ElectricityMaps.

The tests of the policy generator use them as well.
"""
import hashlib
import json
import math

import pandas as pd

BUDGETS = [128, 512, 2048, 8000]
ACC = {0: [0.5, 0.8, 0.8, 0.7], 1: [0.3, 0.6, 0.7, 0.8], 2: [0.1, 0.3, 0.6, 0.7], 3: [0.0, 0.1, 0.2, 0.5]}
DATASETS = [("gsm", 0, 20, "stratified"), ("mathx", 1, 20, "stratified"), ("mathy", 2, 20, "stratified"),
            ("aime_tr", 3, 10, "train"), ("aime_te", 3, 5, "test")]
START = "2026-09-20T10:00:00Z"


def items():
    out = []
    for name, level, n, split in DATASETS:
        for i in range(n):
            if split == "stratified":
                s = "test" if i % 5 == 4 else "train"
            else:
                s = split
            out.append({"sample_id": f"{name}-{i}", "dataset": name, "idx": i, "level": level,
                        "split": s, "question": f"Frage {i}", "gold": "1"})
    return out


def window_tag(budget):
    return "natural" if budget is None else f"b{budget}"


def record(it, budget, hf_id, rank):
    level = it["level"]
    if budget is None:
        correct = rank % 3 != 0
        think = 900 + 37 * rank
        stop = "think_end"
    else:
        correct = (rank % 10) < round(10 * ACC[level][BUDGETS.index(budget)])
        think = budget
        stop = "budget"
    energy = (think + 120) * 2e-8 * (1 + 0.05 * level) * (1 + 0.001 * (rank % 7))
    return {"sample_id": it["sample_id"], "idx": it["idx"], "dataset": it["dataset"], "level": level,
            "model": hf_id, "budget": budget, "seed": 1, "correct": bool(correct), "guess": "1",
            "prompt_tokens": 50, "gen_tokens": think + 20, "answer_tokens": 20, "n_waits": 0,
            "n_rounds": 1, "stop_reason": stop, "answer_finish": "stop", "energy_kwh": energy,
            "energy_thinking_kwh": energy * 0.9, "window_id": f"{window_tag(budget)}-w001",
            "timestamp_utc": START, "thinking": None, "answer": None}


def write_generator_output(results, model="m-small", hf_id="org/m-small"):
    """results/ with items.jsonl, meta.json, all runs, windows.jsonl and first_box.jsonl."""
    its = items()
    text = "".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n" for it in its)
    results.mkdir(parents=True, exist_ok=True)
    (results / "items.jsonl").write_text(text, encoding="utf-8")
    model_dir = results / model
    files = {}
    first_box = []
    for budget in BUDGETS + [None]:
        if budget is None:
            name = "Baseline_seed42.jsonl"
        else:
            name = f"WAIT_budget{budget}.jsonl"
        for rank, it in enumerate(its):
            r = record(it, budget, hf_id, rank)
            files.setdefault(model_dir / it["dataset"] / name, []).append(r)
            # the first box differs from the measured judgment in every seventh record
            correct = r["correct"]
            if rank % 7 == 0:
                correct = not correct
            first_box.append({"sample_id": r["sample_id"], "budget": budget, "correct": correct})
    for path, rows in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (model_dir / "first_box.jsonl").write_text("".join(json.dumps(r) + "\n" for r in first_box),
                                               encoding="utf-8")
    windows = []
    for budget in BUDGETS + [None]:
        for phase in ("think", "answer"):
            windows.append({"window_id": f"{window_tag(budget)}-w001", "phase": phase, "budget": budget,
                            "t_start_utc": START, "steady": True, "preemptions": 0})
    (model_dir / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in windows), encoding="utf-8")
    meta = {"schema_version": 1, "measurement_hash": f"mh-{model}",
            "items_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "config": {"run": {"schema_version": 1, "output_dir": "results", "seed": 42, "store_text": False},
                       "thinking": {"budgets": BUDGETS, "natural": True},
                       "datasets": [{"name": d[0]} for d in DATASETS]},
            "model": {"name": model, "hf_id": hf_id, "revision": "abc123", "chat_template_kwargs": {}},
            "sessions": []}
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return results


def write_ci_csv(path, year=2024):
    """Hourly CI of one year in the ElectricityMaps format (daily and annual cycle)."""
    hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    lines = ["Datetime (UTC),Zone Name,Zone Id,Carbon Intensity gCO₂eq/kWh (direct),"
             "Carbon Intensity gCO₂eq/kWh (LCA),Data Estimated"]
    for h, t in enumerate(hours):
        lca = (380 + 140 * math.sin(2 * math.pi * (t.hour - 6) / 24)
               + 60 * math.cos(2 * math.pi * h / len(hours)) + 15 * math.sin(h * 1.7))
        estimated = "true" if h % 500 == 0 else "false"
        lines.append(f"{t:%Y-%m-%d %H:%M:%S},Germany,DE,{lca * 0.8:.2f},{lca:.2f},{estimated}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
