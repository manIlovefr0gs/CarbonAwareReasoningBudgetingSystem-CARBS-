"""
Sensitivity to the weighting of the difficulty levels
"""
import argparse
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from cab.plots import DEFAULT_CONFIG

TAUS = (0, 1, 2, 5, 10)
# folder name, label, color
SCENARIOS = [
    ("level", "Equal weights (main case)", "#7f7f7f"),
    ("easy", "Easy-heavy (7:6:5:4:3:2:1)", "#1f77b4"),
    ("hard", "Hard-heavy (1:2:3:4:5:6:7)", "#ff7f0e"),
    ("middle", "Middle-heavy (1:2:3:4:3:2:1)", "#2ca02c"),
]
GRID, FRAME, REF = "#ebebeb", "#dcdcdc", "#333333"
MINUS = "-"
FONT = {"font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]}


def model_name(model_id):
    parts = model_id.split("-")
    return "-".join(p.upper() if p == "r1" or p[0].isdigit() else p.capitalize() for p in parts)


def short_name(model_id):
    return model_name(model_id).replace("R1-Distill-", "")


def points_path(out_dir, model_id, scen):
    p = out_dir / model_id / scen / "points.csv"
    if not p.exists() and scen == "level":
        p = out_dir / model_id / "points.csv"
    return p


def load(out_dir, models):
    """{(model, scenario): DataFrame with index punkt}; missing runs are reported and skipped."""
    data, missing = {}, []
    for m in models:
        for scen, *_ in SCENARIOS:
            p = points_path(out_dir, m, scen)
            if p.exists():
                data[(m, scen)] = pd.read_csv(p).set_index("punkt")
            else:
                missing.append(str(p))
    return data, missing


def row(df, tau):
    key = f"System τ={tau}"
    return df.loc[key] if key in df.index else None


def figure(data, models, tau, path):
    scen_here = [s for s in SCENARIOS if any((m, s[0]) in data for m in models)]
    n = len(scen_here)
    step, gap = 1.0, 0.9
    height = 0.75 + 0.2 * n * len(models) + 0.12 * len(models)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, height), sharey=True, gridspec_kw={"wspace": 0.08})
    y, yticks, ylabels, sep = 0.0, [], [], []
    for mi, m in enumerate(models):
        ys = []
        for i, (scen, _, color) in enumerate(scen_here):
            r = row(data[(m, scen)], tau) if (m, scen) in data else None
            if r is not None:
                red = -r.co2_vs_natural_pct
                ax1.barh(y, red, height=0.72, color=color, zorder=3)
                ax2.errorbar(r.diff_natural_pp, y, xerr=[[r.diff_natural_pp - r.diff_natural_lo],
                                                         [r.diff_natural_hi - r.diff_natural_pp]],
                             fmt="o", ms=3.8, color=color, ecolor=color, elinewidth=1.0, capsize=0, zorder=3)
            ys.append(y)
            y += step
        yticks.append(sum(ys) / len(ys))
        ylabels.append(short_name(m))
        if mi < len(models) - 1:
            sep.append(y - step / 2 + gap / 2)
        y += gap
    for ax in (ax1, ax2):
        for s in ax.spines.values():
            s.set_color(FRAME); s.set_linewidth(0.6)
        ax.grid(True, axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=REF, labelsize=6.5, length=0, pad=2)
        for s in sep:
            ax.axhline(s, color=FRAME, linewidth=0.6)
        ax.axvline(0, color=REF, linewidth=0.7, zorder=2)
    ax1.set_yticks(yticks)
    ax1.set_yticklabels(ylabels, fontsize=7, color=REF)
    ax1.set_ylim(y - gap - step / 2 + 0.5, -0.6)
    lo1 = min(0, *(b.get_width() for b in ax1.patches)) if ax1.patches else 0
    hi1 = max(0, *(b.get_width() for b in ax1.patches)) if ax1.patches else 1
    pad = 0.08 * (hi1 - lo1 or 1)
    ax1.set_xlim(lo1 - pad, hi1 + pad)
    ax1.set_xlabel("Emissions saved vs. natural reasoning (%)", fontsize=7, color=REF, labelpad=2)
    ax2.set_xlabel("Accuracy difference vs. natural reasoning (pp)", fontsize=7, color=REF, labelpad=2)
    fmt = lambda v, _: f"{v:g}".replace("-", MINUS)
    for ax in (ax1, ax2):
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))
    handles = [Patch(color=c, label=lab) for _, lab, c in scen_here]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=6.5,
               labelcolor=REF, handlelength=1.0, columnspacing=1.2, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.13, right=0.98, top=1 - 0.08 / height, bottom=0.62 / height)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def num(x, sign=False):
    s = f"{x:+.1f}" if sign else f"{x:.1f}"
    if s in ("+0.0", "-0.0"):
        s = "0.0"
    return s.replace("-", MINUS)


def cell(r):
    if r is None:
        return "[–]"
    red = num(-r.co2_vs_natural_pct, True)
    d = num(r.diff_natural_pp, True)
    if r.diff_natural_lo > 0 or r.diff_natural_hi < 0:
        d = f"*{d}*"
    iv = f"[{num(r.diff_natural_lo, True)}, {num(r.diff_natural_hi, True)}]"
    return f'[{red} % \\ {d} #text(size: 0.85em, fill: luma(90), "{iv}")]'


def table(data, models):
    ncol = 1 + len(TAUS)
    L = ["#[", "#set text(size: 8.5pt)", "#table(",
         f"  columns: (auto, {', '.join(['1fr'] * len(TAUS))}),",
         "  stroke: none,", "  inset: (x: 4pt, y: 3.5pt),",
         "  align: (x, y) => if x == 0 { left + horizon } else { center + horizon },",
         "  table.hline(stroke: 0.8pt),",
         "  table.header([*Weighting*], " + ", ".join(
             f"[*{'Most accurate policy' if t == 0 else f'τ = {t}'}*]" for t in TAUS) + "),",
         "  table.hline(stroke: 0.5pt),"]
    for m in models:
        L.append(f"  table.cell(colspan: {ncol}, fill: luma(238))[*{model_name(m)}*],")
        for scen, lab, _ in SCENARIOS:
            if (m, scen) not in data:
                continue
            df = data[(m, scen)]
            L.append("  " + ", ".join([f"[{lab}]"] + [cell(row(df, t)) for t in TAUS]) + ",")
    L += ["  table.hline(stroke: 0.8pt),", ")", "]", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--tau", type=int, default=2, choices=TAUS, help="operating point of the figure")
    ap.add_argument("--out", help="overrides <output_dir> as the target folder")
    a = ap.parse_args(argv)
    cfg = Path(a.config)
    if not cfg.exists():
        raise SystemExit(f"{cfg} nicht gefunden; --config angeben")
    with open(cfg, "rb") as fh:
        run = tomllib.load(fh)["run"]
    out_dir = (cfg.parent / run["output_dir"]).resolve()
    models = run["models"]
    data, missing = load(out_dir, models)
    for p in missing:
        print(f"  fehlt: {p}")
    if not data:
        raise SystemExit("keine points.csv gefunden")
    target = Path(a.out) if a.out else out_dir
    fdir, tdir = target / "figures" / "weights", target / "tables"
    fdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(FONT):
        figure(data, models, a.tau, fdir / f"weights_tau{a.tau}")
    (tdir / "tab_weights.typ").write_text(table(data, models), encoding="utf-8")
    print(f"\nAblesepunkt τ = {a.tau}: Reduktion gegenueber natural reasoning (%) | Δ Genauigkeit (pp) [Intervall]")
    for m in models:
        for scen, lab, _ in SCENARIOS:
            if (m, scen) in data and (r := row(data[(m, scen)], a.tau)) is not None:
                print(f"  {short_name(m):10s} {scen:7s} {-r.co2_vs_natural_pct:+7.1f} | "
                      f"{r.diff_natural_pp:+5.1f} [{r.diff_natural_lo:+5.1f}, {r.diff_natural_hi:+5.1f}]")
    print(f"\ngeschrieben: {fdir.resolve()}  und  {(tdir / 'tab_weights.typ').resolve()}")
