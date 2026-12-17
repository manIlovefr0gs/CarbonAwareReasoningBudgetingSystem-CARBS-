"""Run diagnosis, not an evaluation: coverage, flags, energy, run time, idle """
from __future__ import annotations

import json

import pandas as pd

from . import store
from .config import Config, ModelCfg


def run(cfg: Config, only_model: str | None = None) -> None:
    items = pd.DataFrame(store.read_jsonl(cfg.output_dir / "items.jsonl"))
    if items.empty:
        raise SystemExit(f"Keine items.jsonl unter {cfg.output_dir} – noch kein Lauf.")
    print(f"Fragen: {len(items)} | Split: {items['split'].value_counts().to_dict()}")
    for model in cfg.models:
        if only_model in (None, model.name):
            report(cfg, model, items)


def _label(budget) -> str:
    return "natural" if budget is None or pd.isna(budget) else str(int(budget))


def report(cfg: Config, model: ModelCfg, items: pd.DataFrame) -> None:
    model_dir = cfg.output_dir / model.name
    print(f"\n==================== {model.name} ({model.hf_id})")
    if not (model_dir / store.META).exists():
        print("keine Daten")
        return
    if (model_dir / store.PENDING).exists():
        print("! pending.json vorhanden – Lauf wurde beim Schreiben unterbrochen")
    meta = json.loads((model_dir / store.META).read_text(encoding="utf-8"))
    runs = [_label(b) for b in cfg.runs()]
    recs = pd.DataFrame([r for b in cfg.runs() for d in cfg.datasets
                         for r in store.read_jsonl(store.run_file(model_dir, d.name, b, cfg.run.seed))])
    if recs.empty:
        print("keine Records")
        return
    recs["run"] = pd.Categorical([_label(b) for b in recs["budget"]], categories=runs)
    recs["think_tokens"] = recs["gen_tokens"] - recs["answer_tokens"]
    recs["energy_kwh"] = recs["energy_kwh"].astype(float)       # empty for the budgets of a sweep

    expected = items.groupby("dataset").size()
    coverage = pd.crosstab(recs["dataset"], recs["run"], dropna=False).reindex(expected.index, fill_value=0)
    print(f"\nAbdeckung (Soll je Lauf: {expected.to_dict()})\n{coverage.to_string()}")
    if (coverage.values < expected.values[:, None]).any():
        print("! unvollständige Läufe")
    if set(recs["model"]) != {model.hf_id}:
        print(f"! fremde Modelle im Ordner: {sorted(set(recs['model']) - {model.hf_id})}")

    print("\nDenkende je Lauf\n" + pd.crosstab(recs["run"], recs["stop_reason"]).to_string())
    print("\nAntwortende je Lauf\n" + pd.crosstab(recs["run"], recs["answer_finish"]).to_string())
    forced = recs[recs["budget"].notna()]
    off = forced[forced["think_tokens"] != forced["budget"]]
    print(f"\nBudget-Läufe mit Denk-Token ≠ Budget: {len(off)}")
    if not forced.empty:
        print("\nWait je Aufgabe (Mittel je Budget)\n"
              + forced.groupby("run", observed=True)["n_waits"].mean().round(2).to_string())

    by_level = recs.groupby(["run", "level"], observed=True).agg(
        n=("correct", "size"), acc=("correct", "mean"), think_tokens=("think_tokens", "mean"),
        energy_wh=("energy_kwh", lambda s: 1e3 * s.mean()))
    print("\nAccuracy je Stufe\n" + by_level["acc"].unstack("run").round(3).to_string())
    print("\nEnergie je Lauf [Wh/Aufgabe, brutto]\n"
          + (1e3 * recs.groupby("run", observed=True)["energy_kwh"].mean()).round(4).to_string())
    if cfg.thinking.sweep:
        print("(Sweep: die Budgets sind aus einem Trace abgeschnitten und nicht einzeln gemessen – ohne Energie)")

    wins = pd.DataFrame(store.read_jsonl(model_dir / store.WINDOWS))
    if not wins.empty:
        wins["run"] = [_label(b) for b in wins["budget"]]
        e = wins["steady_energy_j"].where(wins["steady"], wins["energy_j"])
        t = wins["steady_duration_s"].where(wins["steady"], wins["duration_s"])
        cols = {"fenster": ("window_id", "count"), "anfragen": ("n_requests", "sum"),
                "dauer_s": ("duration_s", "sum"), "stationär": ("steady", "mean"),
                "J_je_Token": ("j_per_token", "mean"),
                "verdrängt": ("preemptions", lambda s: s.sum(min_count=1))}
        idle = meta["sessions"][0]["idle"]
        for name in ("loaded_start", "deep"):       # k = gross/net – should be constant across budgets
            if name in idle:
                wins[f"k_{name}"] = e / (e - idle[name]["power_w"] * t)
                cols[f"k_{name}"] = (f"k_{name}", "mean")
        table = wins.groupby(["run", "phase"]).agg(**cols)
        table.insert(3, "s_je_Anfrage", table["dauer_s"] / table["anfragen"])
        print("\nMessfenster\n" + table.reindex(runs, level=0).round(4).to_string())
        print(f"Laufzeit aller Fenster: {wins['duration_s'].sum() / 3600:.2f} h "
              f"(ohne Laden, Leerlauf und Aufwärmen)")

    print("\nLeerlauf je Sitzung [W] (stabil?)")
    for i, s in enumerate(meta["sessions"]):
        cells = [f"{k}={v['power_w']:.1f}{'' if v['stable'] else ' (instabil)'}" for k, v in s["idle"].items()]
        print(f"  #{i + 1} {s['started_utc']} → {s['finished_utc'] or 'offen'}: {', '.join(cells) or '—'}")

    out = model_dir / "diagnose.csv"
    by_level.to_csv(out)
    print(f"\nTabelle je Lauf/Stufe: {out}")
