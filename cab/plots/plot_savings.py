"""
Scatter plot of all methods per model, relative to natural reasoning (one panel per model).

Without arguments the command reads configs/eval/DE.toml:
  [run] output_dir -> <output_dir>/<model>/<weights>/points.csv (from python main.py eval)
  [run] models     -> models and order
  --variants-dir   -> <variants-dir>/<model>/<weights>/variants_points.csv (variants); default: [run] output_dir
                      of the config with the same name in configs/variants/ (e.g. configs/variants/DE.toml)
Figures to <output_dir>/figures/<weights>/savings_panels/.

Per panel:
  x  emissions relative to natural reasoning, logarithmic. The labels show the change in percent
     (0 = natural reasoning, -50 = half the emissions, +100 = double the emissions).
  y  difference in accuracy to natural reasoning in percentage points.
  Shown: policy at the five operating points and Oracle (with 95 % interval from points.csv), natural reasoning
  (reference point at 0 | 0), and difficulty-only and carbon-only at the operating point (without interval,
  because variants_points.csv has none relative to natural reasoning).
  The legend is a separate file savings_legend.(svg|png) in the same folder.

  python main.py plots savings
  python main.py plots savings --variants-dir outputs/variants/DE --out figures
"""
import argparse
import math
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, NullLocator
from cab.plots import DEFAULT_CONFIG, variants_dir

POINT, REF, GRID, FRAME, ZERO = "#3b7fa0", "#333333", "#ebebeb", "#dcdcdc", "#b0b0b0"
TAUS = (0, 1, 2, 5, 10)
TAU_OP = 2      # operating point at which the variants are shown
VARIANTS = (("difficulty-only", "^", 4.4, "Difficulty-only"), ("carbon-only", "s", 3.8, "Carbon-only"))
XTICKS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50)
FONT = {"font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]}


def slug(model_id):
    return model_id.replace("r1-distill-", "")


def row(r, nat):
    return dict(ratio=r.co2_mg / nat.co2_mg, acc=r.diff_natural_pp, lo=r.diff_natural_lo, hi=r.diff_natural_hi)


def load(out_dir, var_dir, model_id, weights):
    p = pd.read_csv(out_dir / model_id / weights / "points.csv").set_index("punkt")
    nat = p.loc["natural"]
    d = {"tau": {t: row(p.loc[f"System τ={t}"], nat) for t in TAUS}, "oracle": row(p.loc["oracle"], nat)}
    d["variants"] = {}
    vp_path = var_dir / model_id / weights / "variants_points.csv"
    if not vp_path.exists():
        print(f"  {vp_path} fehlt: keine Punkte fuer difficulty-only und carbon-only")
        return d
    vp = pd.read_csv(vp_path)
    at = vp[vp.punkt == f"τ={TAU_OP}"].set_index("variante")
    op = p.loc[f"System τ={TAU_OP}"]
    if "full system" in at.index and abs(at.loc["full system"].co2_mg / op.co2_mg - 1) > 1e-6:
        print("  WARNUNG: full system in variants_points.csv weicht von points.csv ab (verschiedene Laeufe?)")
    for name, *_ in VARIANTS:
        if name not in at.index or str(at.loc[name].erreicht) != "True":
            print(f"  {name}: Ablesepunkt tau={TAU_OP} nicht erreicht, kein Punkt")
            continue
        v = at.loc[name]
        d["variants"][name] = dict(ratio=v.co2_mg / nat.co2_mg, acc=(v.test_acc - nat.test_acc) * 100)
        print(f"  {name} (tau={TAU_OP}): Emissionen {(v.co2_mg / nat.co2_mg - 1) * 100:+.1f} %, "
              f"Genauigkeit {(v.test_acc - nat.test_acc) * 100:+.1f} pp gegenueber natural reasoning")
    return d


def limits(data):
    """Shared axis limits for all models, determined from the data."""
    xs, lo, hi = [1.0], [], []
    for d in data.values():
        marks = list(d["tau"].values()) + [d["oracle"]]
        var = list(d["variants"].values())
        xs += [q["ratio"] for q in marks + var]
        lo += [q["lo"] for q in marks] + [v["acc"] for v in var]
        hi += [q["hi"] for q in marks] + [v["acc"] for v in var]
    y_lo = 5 * math.floor((min(lo + [0]) - 1) / 5)
    y_hi = 5 * math.ceil((max(hi + [0]) + 3) / 5)      # room for the label above the interval
    return (min(xs) / 1.3, max(xs) * 1.3), (y_lo, y_hi)


def change_label(ratio):
    c = round((ratio - 1) * 100)
    return "0" if c == 0 else f"{c:+d}".replace("-", "−")


def interval(ax, q, fmt, **kw):
    ax.errorbar(q["ratio"], q["acc"], yerr=[[q["acc"] - q["lo"]], [q["hi"] - q["acc"]]], fmt=fmt,
                elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=4, **kw)


def panel(d, path, xlim, ylim):
    fig, ax = plt.subplots(figsize=(2.45, 1.9))
    ax.set_facecolor("white")
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(FRAME); s.set_linewidth(0.6)
    ax.axhline(0, color=ZERO, linewidth=0.7, zorder=1)
    ax.axvline(1, color=ZERO, linewidth=0.7, zorder=1)
    for name, marker, ms, _ in VARIANTS:
        v = d["variants"].get(name)
        if v is not None:
            ax.plot([v["ratio"]], [v["acc"]], linestyle="none", marker=marker, ms=ms, mfc="none", mec=REF,
                    mew=0.8, zorder=5)
    for t in TAUS:
        q = d["tau"][t]
        interval(ax, q, "o", ms=3.6, color=POINT, mec="white", mew=0.4)
        ax.annotate(str(t), (q["ratio"], q["hi"]), xytext=(0, 1.5), textcoords="offset points", ha="center",
                    va="bottom", fontsize=5.5, color=POINT)
    interval(ax, d["oracle"], "D", ms=3.4, color=REF)
    ax.scatter([1], [0], marker="o", s=16, color=REF, zorder=6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ticks = [t for t in XTICKS if xlim[0] <= t <= xlim[1]]
    ax.set_xticks(ticks)
    ax.set_xticklabels([change_label(t) for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.tick_params(colors=REF, labelsize=6, length=0, pad=2)
    ax.set_xlabel("Emissions vs. natural reasoning (%)", fontsize=7, color=REF, labelpad=1)
    ax.set_ylabel("Accuracy difference (pp)", fontsize=7, color=REF, labelpad=2)
    fig.tight_layout(pad=0.2)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def legend(path):
    def mark(label, **kw):
        return Line2D([], [], linestyle="none", label=label, **kw)

    var = [mark(f"{label} (τ = {TAU_OP})", marker=m, ms=ms, mfc="none", mec=REF, mew=0.8)
           for _, m, ms, label in VARIANTS]
    h = [mark("Policy at read-off point (τ)", marker="o", ms=3.6, color=POINT),
         *var,
         mark("Oracle", marker="D", ms=3.4, color=REF),
         mark("Natural reasoning", marker="o", ms=3.6, color=REF),
         Line2D([], [], color=POINT, linewidth=0.7, label="95% interval")]
    fig = plt.figure(figsize=(7.2, 0.3))
    fig.legend(handles=h, loc="center", ncol=len(h), frameon=False, fontsize=6.5, labelcolor=REF,
               columnspacing=1.2, handletextpad=0.4)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--variants-dir", help="folder with <model>/<weights>/variants_points.csv")
    ap.add_argument("--out", help="overrides <output_dir>/figures/<weights>")
    a = ap.parse_args(argv)
    cfg = Path(a.config)
    if not cfg.exists():
        raise SystemExit(f"{cfg} nicht gefunden; --config angeben")
    with open(cfg, "rb") as fh:
        run = tomllib.load(fh)["run"]
    base = cfg.parent
    out_dir = (base / run["output_dir"]).resolve()
    var_dir = Path(a.variants_dir).resolve() if a.variants_dir else variants_dir(cfg)
    pdir = (Path(a.out) if a.out else out_dir / "figures" / run["weights"]) / "savings_panels"
    pdir.mkdir(parents=True, exist_ok=True)
    data = {}
    for m in run["models"]:
        print(m)
        data[m] = load(out_dir, var_dir, m, run["weights"])
    xlim, ylim = limits(data)
    with plt.rc_context(FONT):
        for m, d in data.items():
            panel(d, pdir / f"savings_{slug(m)}", xlim, ylim)
        legend(pdir / "savings_legend")
    print(f"geschrieben nach {pdir.resolve()}")
