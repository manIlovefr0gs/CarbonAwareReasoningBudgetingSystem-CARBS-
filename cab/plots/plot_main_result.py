"""
Main result at the operating point: policy vs. natural reasoning, all models in one panel.

Without arguments the command reads configs/eval/DE.toml:
  [run] output_dir -> <output_dir>/<model>/<weights>/points.csv (from python main.py eval)
  [run] models     -> models and order
Two figures to <output_dir>/figures/<weights>/main_panels/ (tau in the file name):
  main_tau2_emissions  change in emissions vs. natural reasoning in percent (without interval)
  main_tau2_accuracy   difference in accuracy in percentage points with 95 % interval from points.csv
In both panels the zero line is natural reasoning.

  python main.py plots main_result
  python main.py plots main_result --tau 5 --out figures
"""
import argparse
import math
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator
from cab.plots import DEFAULT_CONFIG

POINT, REF, GRID, FRAME, ZERO = "#3b7fa0", "#333333", "#ebebeb", "#dcdcdc", "#b0b0b0"
MODEL_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")     # only with --model-colors, in the order of the config
MODEL_MARKERS = ("o", "s", "^")
NAMES = {"r1-distill-qwen-1.5b": "Qwen-1.5B", "r1-distill-qwen-7b": "Qwen-7B", "r1-distill-llama-8b": "Llama-8B"}
SIZE = (2.45, 1.9)
FONT = {"font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]}


def signed(v):
    return f"{v:+.1f}".replace("-", "−")


def load(out_dir, model_id, weights, tau):
    path = out_dir / model_id / weights / "points.csv"
    p = pd.read_csv(path).set_index("punkt")
    key = f"System τ={tau}"
    if key not in p.index:
        raise SystemExit(f"{path}: Ablesepunkt tau={tau} fehlt")
    r = p.loc[key]
    return dict(name=NAMES.get(model_id, model_id), co2=r.co2_vs_natural_pct, acc=r.diff_natural_pp,
                lo=r.diff_natural_lo, hi=r.diff_natural_hi)


def axes(n):
    fig, ax = plt.subplots(figsize=SIZE)
    ax.set_facecolor("white")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(FRAME); s.set_linewidth(0.6)
    ax.axhline(0, color=ZERO, linewidth=0.7, zorder=1)
    ax.set_xlim(-0.6, n - 0.4)
    ax.tick_params(colors=REF, labelsize=6, length=0, pad=2)
    return fig, ax


def save(fig, path):
    fig.tight_layout(pad=0.2)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def emissions(rows, path, colors):
    fig, ax = axes(len(rows))
    vals = [r["co2"] for r in rows]
    y_lo = min(-100, 25 * math.floor(min(vals) / 25))
    y_hi = 5 * math.ceil((max(0, max(vals)) + 12) / 5)
    ax.bar(range(len(rows)), vals, width=0.42, color=colors, linewidth=0, zorder=3)
    for i, v in enumerate(vals):
        if v < y_lo + 0.14 * (y_hi - y_lo):      # no room below the bar: value inside the bar
            ax.annotate(signed(v) + "%", (i, v), xytext=(0, 2), textcoords="offset points", ha="center",
                        va="bottom", fontsize=6, color="white", zorder=4)
        else:
            below = v < 0
            ax.annotate(signed(v) + "%", (i, v), xytext=(0, -2 if below else 2), textcoords="offset points",
                        ha="center", va="top" if below else "bottom", fontsize=6, color=REF, zorder=4)
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["name"] for r in rows])
    ax.set_ylabel("Emissions vs. natural reasoning (%)", fontsize=7, color=REF, labelpad=2)
    save(fig, path)


def accuracy(rows, path, colors, markers):
    fig, ax = axes(len(rows))
    for i, r in enumerate(rows):
        ax.errorbar(i, r["acc"], yerr=[[r["acc"] - r["lo"]], [r["hi"] - r["acc"]]], fmt=markers[i], ms=4.2,
                    color=colors[i], mec="white", mew=0.4, elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=4)
        ax.annotate(signed(r["acc"]), (i, r["acc"]), xytext=(5, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=6, color=REF, zorder=5)
    lim = 5 * math.ceil((max(max(abs(r["lo"]), abs(r["hi"])) for r in rows) + 1.5) / 5)
    ax.set_ylim(-lim, lim)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["name"] for r in rows])
    ax.set_ylabel("Accuracy difference (pp)", fontsize=7, color=REF, labelpad=2)
    save(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--tau", type=int, default=2, choices=(0, 1, 2, 5, 10), help="operating point (default: 2)")
    ap.add_argument("--model-colors", action="store_true", help="color and marker per model instead of uniform blue")
    ap.add_argument("--out", help="overrides <output_dir>/figures/<weights>")
    a = ap.parse_args(argv)
    cfg = Path(a.config)
    if not cfg.exists():
        raise SystemExit(f"{cfg} nicht gefunden; --config angeben")
    with open(cfg, "rb") as fh:
        run = tomllib.load(fh)["run"]
    out_dir = (cfg.parent / run["output_dir"]).resolve()
    rows = [load(out_dir, m, run["weights"], a.tau) for m in run["models"]]
    print(f"Ablesepunkt tau={a.tau}, gegenueber natural reasoning:")
    for r in rows:
        print(f"  {r['name']:<10} Emissionen {r['co2']:+6.1f} %   Genauigkeit {r['acc']:+5.1f} pp "
              f"[{r['lo']:+5.1f}; {r['hi']:+5.1f}]")
    n = len(rows)
    if a.model_colors:
        colors = [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(n)]
        markers = [MODEL_MARKERS[i % len(MODEL_MARKERS)] for i in range(n)]
    else:
        colors, markers = [POINT] * n, ["o"] * n
    pdir = (Path(a.out) if a.out else out_dir / "figures" / run["weights"]) / "main_panels"
    pdir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(FONT):
        emissions(rows, pdir / f"main_tau{a.tau}_emissions", colors)
        accuracy(rows, pdir / f"main_tau{a.tau}_accuracy", colors, markers)
    print(f"geschrieben nach {pdir.resolve()}")
