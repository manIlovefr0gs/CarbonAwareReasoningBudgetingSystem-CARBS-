"""
  python main.py plots cost
  python main.py plots cost --results-dir data/results
"""
import argparse
import csv
import json
import tomllib
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from cab.plots import DEFAULT_CONFIG

J_PER_KWH = 3.6e6
TAUS = (1, 2, 5, 10)
TS = "%Y-%m-%dT%H:%M:%SZ"


def read_jsonl(path):
    """Read line by line; a truncated last line is skipped."""
    bad = None
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            if bad is not None:
                raise SystemExit(f"{path}: Zeile {bad} ist kein gueltiges JSON")
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                bad = i


def run_label(budget):
    return "natural" if budget is None else str(int(budget))


def run_order(label):
    return (1, 0) if label == "natural" else (0, int(label))


def load_windows(model_dir):
    """Windows from all windows*.jsonl. Key: (window_id, start time of the thinking phase)."""
    rows, seen = [], set()
    for path in sorted(model_dir.glob("windows*.jsonl")):
        for w in read_jsonl(path):
            key = (w["window_id"], w["phase"], w["t_start_utc"])
            if key not in seen:                     # the same row in two files only once
                seen.add(key)
                rows.append(w)
    by_id = defaultdict(list)
    for w in rows:
        by_id[w["window_id"]].append(w)
    windows = {}
    for wid, group in by_id.items():
        current = None                              # the same window_id can occur in two sessions
        for w in sorted(group, key=lambda r: r["t_start_utc"]):
            if w["phase"] == "think":
                current = {"window_id": wid, "budget": w.get("budget"), "think": w, "answer": None}
                windows[(wid, w["t_start_utc"])] = current
            elif current is not None and current["answer"] is None:
                current["answer"] = w
    return windows


def load_records(model_dir, split_of):
    """Per record only the fields that are needed."""
    recs, unknown, no_think = [], 0, 0
    files = sorted(model_dir.glob("*/WAIT_budget*.jsonl")) + sorted(model_dir.glob("*/Baseline_seed*.jsonl"))
    for path in files:
        for r in read_jsonl(path):
            split = split_of.get(r["sample_id"])
            if split is None:
                unknown += 1
                continue
            e_all = float(r["energy_kwh"])
            if r.get("energy_thinking_kwh") is None:
                no_think += 1
                e_think = e_all
            else:
                e_think = float(r["energy_thinking_kwh"])
            recs.append({"sample_id": r["sample_id"], "run": run_label(r.get("budget")), "split": split,
                         "e_think": e_think, "e_ans": e_all - e_think,
                         "wkey": (r.get("window_id"), r.get("timestamp_utc"))})
    return recs, unknown, no_think, len(files)


def meta_lines(model_dir):
    out = []
    for path in sorted(model_dir.glob("meta*.json")):
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out.append(f"  {path.name}: nicht lesbar")
            continue
        cfg = m.get("config", {})
        budgets = cfg.get("thinking", {}).get("budgets", [])
        sess = [f"{s.get('started_utc')} bis {s.get('finished_utc') or 'offen'}" for s in m.get("sessions", [])]
        out.append(f"  {path.name}: parallele Sequenzen {cfg.get('engine', {}).get('max_num_seqs', '?')}, "
                   f"Antwortlimit {cfg.get('answer', {}).get('max_tokens', '?')} Tokens, "
                   f"Fenstergroesse {cfg.get('energy', {}).get('window_size', '?')}, "
                   f"Budgets {budgets[0] if budgets else '-'} bis {budgets[-1] if budgets else '-'} ({len(budgets)}), "
                   f"natural {cfg.get('thinking', {}).get('natural', '?')}")
        for s in sess:
            out.append(f"    Sitzung {s}")
    return out


def evaluate_model(model_dir, split_of):
    windows = load_windows(model_dir)
    recs, unknown, no_think, n_files = load_records(model_dir, split_of)
    if not recs:
        raise SystemExit(f"{model_dir}: keine Records gefunden (erwartet <datensatz>/WAIT_budget<B>.jsonl)")
    # If the start time does not match but the window_id exists exactly once, that window applies.
    ids = defaultdict(list)
    for key in windows:
        ids[key[0]].append(key)
    for r in recs:
        if r["wkey"] not in windows and len(ids.get(r["wkey"][0], ())) == 1:
            r["wkey"] = ids[r["wkey"][0]][0]

    # attributed energy per window, to split the counter value
    att_in_window = defaultdict(lambda: {"think": 0.0, "ans": 0.0, "n": 0})
    for r in recs:
        if r["wkey"] in windows:
            a = att_in_window[r["wkey"]]
            a["think"] += r["e_think"]; a["ans"] += r["e_ans"]; a["n"] += 1

    runs = defaultdict(lambda: defaultdict(float))
    seen, dup = set(), 0
    for r in recs:
        if (r["sample_id"], r["run"]) in seen:
            dup += 1
        seen.add((r["sample_id"], r["run"]))
        d, s = runs[r["run"]], r["split"]
        d[f"n_{s}"] += 1
        d[f"att_think_{s}"] += r["e_think"]
        d[f"att_ans_{s}"] += r["e_ans"]
        w = windows.get(r["wkey"])
        if w is None:
            d["n_without_window"] += 1
            continue
        a = att_in_window[r["wkey"]]
        share_t = r["e_think"] / a["think"] if a["think"] > 0 else 0.0
        share_a = r["e_ans"] / a["ans"] if a["ans"] > 0 else 0.0
        ans = w["answer"] or {"energy_j": 0.0, "duration_s": 0.0}
        d[f"meter_{s}"] += (w["think"]["energy_j"] * share_t + ans["energy_j"] * share_a) / J_PER_KWH
        d[f"hours_{s}"] += (w["think"]["duration_s"] * share_t + ans["duration_s"] * share_a) / 3600

    used = {k for k in att_in_window}
    for key in used:                                 # per run: windows, time span, preemptions
        w = windows[key]
        d = runs[run_label(w["budget"])]
        d["windows"] += 1
        d["window_requests"] += w["think"].get("n_requests", 0)
        d["preemptions"] += (w["think"].get("preemptions") or 0) + ((w["answer"] or {}).get("preemptions") or 0)
        start = datetime.strptime(w["think"]["t_start_utc"], TS)
        last = w["answer"] or w["think"]
        end = datetime.strptime(last["t_start_utc"], TS) + timedelta(seconds=last["duration_s"])
        d["start"] = min(d["start"], start) if d.get("start") else start
        d["end"] = max(d["end"], end) if d.get("end") else end
    unused = [k for k in windows if k not in used]
    notes = []
    e_used = sum(windows[k]["think"]["energy_j"] + (windows[k]["answer"] or {"energy_j": 0})["energy_j"] for k in used)
    t_used = sum(windows[k]["think"]["duration_s"] + (windows[k]["answer"] or {"duration_s": 0})["duration_s"]
                 for k in used)
    if t_used:
        notes.append(f"mittlere Leistung in den gezaehlten Fenstern: {e_used / t_used:.2f} W")
    if unknown:
        notes.append(f"{unknown} Records mit sample_id ausserhalb von items.jsonl (nicht gezaehlt)")
    if no_think:
        notes.append(f"{no_think} Records ohne energy_thinking_kwh (ganz der Denkphase zugeschlagen)")
    if dup:
        notes.append(f"{dup} doppelte Paare aus Frage und Lauf (mitgezaehlt)")
    if unused:
        e = sum(windows[k]["think"]["energy_j"] + (windows[k]["answer"] or {"energy_j": 0})["energy_j"] for k in unused)
        ids = ", ".join(sorted({f"{k[0]} ({k[1][:10]})" for k in unused})[:8])
        notes.append(f"{len(unused)} Fenster ohne Records, {e / J_PER_KWH:.4f} kWh, nicht gezaehlt: {ids}")
    return runs, notes, n_files


def read_points(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {row["punkt"]: row for row in csv.DictReader(fh)}


def fmt(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--results-dir", help="overrides [run] results_dir")
    ap.add_argument("--out", help="overrides <output_dir>/cost/<weights>")
    a = ap.parse_args(argv)
    cfg = Path(a.config)
    if not cfg.exists():
        raise SystemExit(f"{cfg} nicht gefunden; --config angeben")
    with open(cfg, "rb") as fh:
        run = tomllib.load(fh)["run"]
    base = cfg.parent
    res_dir = Path(a.results_dir).resolve() if a.results_dir else (base / run["results_dir"]).resolve()
    out_dir = (base / run["output_dir"]).resolve()
    cdir = Path(a.out) if a.out else out_dir / "cost" / run["weights"]
    cdir.mkdir(parents=True, exist_ok=True)

    items_path = res_dir / "items.jsonl"
    if not items_path.exists():
        raise SystemExit(f"{items_path} nicht gefunden; --results-dir angeben")
    split_of = {it["sample_id"]: it["split"] for it in read_jsonl(items_path)}
    n_split = defaultdict(int)
    for s in split_of.values():
        n_split[s] += 1
    print(f"Fragen: {len(split_of)} ({', '.join(f'{k} {v}' for k, v in sorted(n_split.items()))})")

    run_rows, be_rows = [], []
    for model in run["models"]:
        model_dir = res_dir / model
        print(f"\n==================== {model}")
        if not model_dir.exists():
            raise SystemExit(f"{model_dir} nicht gefunden")
        for line in meta_lines(model_dir):
            print(line)
        runs, notes, n_files = evaluate_model(model_dir, split_of)
        print(f"  {n_files} Record-Dateien, {len(runs)} Laeufe")
        print("  Energie in kWh. zuger. = zugerechnet (Records), Zaehler = Messfenster, anteilig auf die Records verteilt.")
        print(f"  {'Lauf':>7} {'Train':>5} {'Test':>4} | {'zuger. Train':>12} {'dav. Antwort':>12} {'zuger. Test':>11} | "
              f"{'Zaehler Train':>13} {'Zaehler Test':>12} {'Z/z':>6} | {'Fenster':>7} {'ohne F.':>7} {'Verdr.':>6} "
              f"{'h Train':>7} | Zeitraum der Fenster (UTC)")
        tot = defaultdict(float)
        incomplete = []
        for label in sorted(runs, key=run_order):
            d = runs[label]
            att_tr = d["att_think_train"] + d["att_ans_train"]
            att_te = d["att_think_test"] + d["att_ans_test"]
            missing = int(d["n_without_window"])
            complete = missing == 0
            meter_tr = d["meter_train"] if complete else None
            meter_te = d["meter_test"] if complete else None
            ratio = (d["meter_train"] + d["meter_test"]) / (att_tr + att_te) if complete and att_tr + att_te else None
            span = f"{d['start']:%Y-%m-%d %H:%M} bis {d['end']:%Y-%m-%d %H:%M}" if d.get("start") else "-"
            print(f"  {label:>7} {int(d['n_train']):>5} {int(d['n_test']):>4} | {att_tr:>12.4f} {d['att_ans_train']:>12.4f} "
                  f"{att_te:>11.4f} | {fmt(meter_tr):>13} {fmt(meter_te):>12} {fmt(ratio, 3):>6} | "
                  f"{int(d['windows']):>7} {missing:>7} {int(d['preemptions']):>6} "
                  f"{fmt(d['hours_train'] if complete else None, 2):>7} | {span}")
            run_rows.append({"model": model, "run": label, "n_train": int(d["n_train"]), "n_test": int(d["n_test"]),
                             "attributed_think_train_kwh": d["att_think_train"],
                             "attributed_answer_train_kwh": d["att_ans_train"],
                             "attributed_think_test_kwh": d["att_think_test"],
                             "attributed_answer_test_kwh": d["att_ans_test"],
                             "meter_train_kwh": "" if meter_tr is None else meter_tr,
                             "meter_test_kwh": "" if meter_te is None else meter_te,
                             "windows": int(d["windows"]), "records_without_window": missing,
                             "preemptions": int(d["preemptions"]),
                             "hours_train": "" if not complete else d["hours_train"],
                             "hours_test": "" if not complete else d["hours_test"],
                             "first_start_utc": f"{d['start']:{TS}}" if d.get("start") else "",
                             "last_end_utc": f"{d['end']:{TS}}" if d.get("end") else ""})
            if label == "natural":
                continue
            tot["att_train"] += att_tr; tot["att_think_train"] += d["att_think_train"]; tot["att_test"] += att_te
            tot["n_runs"] += 1
            if complete:
                tot["meter_train"] += d["meter_train"]; tot["hours_train"] += d["hours_train"]
                tot["att_train_complete"] += att_tr
            else:
                incomplete.append(label)
        for n in notes:
            print(f"  Hinweis: {n}")
        print(f"  Aufwand des Systems ({int(tot['n_runs'])} Budgetlaeufe, Trainingsfragen):")
        print(f"    zugerechnet: {tot['att_train']:.4f} kWh (davon Denkphase {tot['att_think_train']:.4f} kWh); "
              f"mit Testfragen waeren es {tot['att_train'] + tot['att_test']:.4f} kWh")
        if incomplete:
            print(f"    Zaehler: unvollstaendig, bei den Laeufen {', '.join(incomplete)} fehlen Fenster. "
                  f"Uebrige Laeufe: Zaehler {tot['meter_train']:.4f} kWh gegenueber zugerechnet "
                  f"{tot['att_train_complete']:.4f} kWh, {tot['hours_train']:.1f} GPU-Stunden")
        else:
            print(f"    Zaehler:     {tot['meter_train']:.4f} kWh (Zaehler / zugerechnet = "
                  f"{tot['meter_train'] / tot['att_train']:.4f}), {tot['hours_train']:.1f} GPU-Stunden")

        ppath = out_dir / model / run["weights"] / "points.csv"
        if not ppath.exists():
            print(f"  {ppath} fehlt: kein Ausgleich berechnet")
            continue
        p = read_points(ppath)
        nat_mg, nat_j = float(p["natural"]["co2_mg"]), float(p["natural"]["energy_j"])
        ci = nat_mg / nat_j * 3600                                  # mean CI in g/kWh
        variants = [("zugerechnet", tot["att_train"])]
        if not incomplete:
            variants.append(("Zaehler", tot["meter_train"]))
        print(f"  Ausgleich, mittlere CI {ci:.2f} g/kWh, natural reasoning {nat_mg:.3f} mg je Anfrage:")
        for name, kwh in variants:
            grams = kwh * ci
            print(f"    Energie {name}: {kwh:.4f} kWh x {ci:.2f} g/kWh = {grams:.1f} g CO2eq")
            for t in TAUS:
                full_mg = float(p[f"System τ={t}"]["co2_mg"])
                saving = nat_mg - full_mg
                n = grams * 1000 / saving if saving > 0 else None
                txt = f"{n:,.0f}".replace(",", " ") if n is not None else "nie (keine Ersparnis)"
                print(f"      tau={t:>2}: full system {full_mg:8.3f} mg, Ersparnis {saving:+9.3f} mg je Anfrage "
                      f"-> Anfragen bis zum Ausgleich: {txt}")
                be_rows.append({"model": model, "energy_basis": name, "tau": t, "energy_kwh": kwh,
                                "mean_ci_g_kwh": ci, "measurement_g": grams, "natural_mg": nat_mg,
                                "full_system_mg": full_mg, "saving_mg": saving,
                                "requests_to_break_even": "" if n is None else n})

    for name, rows in (("measurement_runs.csv", run_rows), ("breakeven.csv", be_rows)):
        if rows:
            with open(cdir / name, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(f"\ngeschrieben nach {cdir.resolve()}")
