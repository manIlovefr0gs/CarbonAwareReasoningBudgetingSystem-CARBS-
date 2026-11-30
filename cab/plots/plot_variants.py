"""
Without arguments the command reads configs/eval/DE.toml:
  [run] output_dir -> <output_dir>/<model>/<weights>/points.csv (natural reasoning), figures to <output_dir>/figures
  [run] models     -> models and order
  --variants-dir   -> <variants-dir>/<model>/<weights>/variants_points.csv (variants); default: [run] output_dir
                      of the config with the same name in configs/variants/ (e.g. configs/variants/DE.toml)
Figures to <output_dir>/figures/variants_panels/ (one file per model, plus the legend).

  python main.py plots variants
  python main.py plots variants --variants-dir outputs/variants/DE
"""
import argparse
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator
from cab.plots import DEFAULT_CONFIG, variants_dir

GRID, FRAME, REF = "#ebebeb", "#dcdcdc", "#333333"
POINTS = ("peak", "τ=1", "τ=2", "τ=5", "τ=10")
XLABELS = ("0", "1", "2", "5", "10")
NAT_LS = (0, (4, 2))  # natural reasoning as a dashed reference line
# variant, name in the legend, marker, fill, edge, offset on the x axis
STYLE = [
    ("fixed budget", "Fixed budget", "s", "white", REF, -0.18),
    ("carbon-only", "Carbon-only", "^", "#1baf7a", "#1baf7a", -0.06),
    ("difficulty-only", "Difficulty-only", "D", "#eb6834", "#eb6834", 0.06),
    ("full system", "Full system", "o", "#3b7fa0", "#3b7fa0", 0.18),
]
FONT = {"font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]}


def slug(model_id):
    return model_id.replace("r1-distill-", "")


def load(out_dir, var_dir, model_id, weights):
    p = pd.read_csv(out_dir / model_id / weights / "points.csv").set_index("punkt")
    vp = pd.read_csv(var_dir / model_id / weights / "variants_points.csv")
    vp = vp[vp.erreicht.astype(str) == "True"]
    d = {}
    for v, *_ in STYLE:
        sub = vp[vp.variante == v].set_index("punkt")
        d[v] = {pt: sub.loc[pt, "co2_mg"] for pt in POINTS if pt in sub.index}
    return d, p.loc["natural", "co2_mg"]


def log_ticks(lo, hi):
    ticks, dec = [], 10.0 ** int(f"{lo:e}".split("e")[1])
    while dec <= hi * 10:
        ticks += [m * dec for m in (1, 2, 5) if lo <= m * dec <= hi]
        dec *= 10
    return ticks


def tick_label(v):
    return f"{v:g}" if v >= 1 else f"{v:.1f}"


def panel(d, natural, path):
    fig, ax = plt.subplots(figsize=(2.45, 1.9))
    ax.set_facecolor("white")
    ax.set_yscale("log")
    for s in ax.spines.values():
        s.set_color(FRAME); s.set_linewidth(0.6)
    vals = [v for series in d.values() for v in series.values()] + [natural]
    lo, hi = min(vals) / 1.6, max(vals) * 1.6
    ax.axhline(natural, color=REF, linewidth=0.8, linestyle=NAT_LS, zorder=3)
    for name, _, marker, fill, edge, dx in STYLE:
        xs = [i + dx for i, pt in enumerate(POINTS) if pt in d[name]]
        ys = [d[name][pt] for pt in POINTS if pt in d[name]]
        ax.plot(xs, ys, linestyle="none", marker=marker, ms=3.6, mfc=fill, mec=edge, mew=0.8, zorder=4)
    ax.set_ylim(lo, hi)
    ticks = log_ticks(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([tick_label(t) for t in ticks])
    ax.set_xticks(range(len(POINTS)))
    ax.set_xticklabels(XLABELS)
    ax.set_xlim(-0.5, len(POINTS) - 0.5)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    for i in range(1, len(POINTS)):
        ax.axvline(i - 0.5, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=REF, labelsize=6, length=0, pad=2)
    ax.set_xlabel("Read-off point τ (0 = most accurate policy)", fontsize=7, color=REF, labelpad=1)
    ax.set_ylabel("CO2eq per request (mg)", fontsize=7, color=REF, labelpad=2)
    fig.tight_layout(pad=0.2)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def legend(path):
    h = [Line2D([], [], linestyle="none", marker=m, ms=3.6, mfc=f, mec=e, mew=0.8, label=lab)
         for _, lab, m, f, e, _ in STYLE]
    h.append(Line2D([], [], color=REF, linewidth=0.8, linestyle=NAT_LS, label="Natural reasoning"))
    fig = plt.figure(figsize=(7.2, 0.3))
    fig.legend(handles=h, loc="center", ncol=len(h), frameon=False, fontsize=6.5, labelcolor=REF,
               columnspacing=1.4)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--variants-dir", help="folder with <model>/<weights>/variants_points.csv")
    ap.add_argument("--out", help="overrides <output_dir>/figures")
    a = ap.parse_args(argv)
    cfg = Path(a.config)
    if not cfg.exists():
        raise SystemExit(f"{cfg} nicht gefunden; --config angeben")
    with open(cfg, "rb") as fh:
        run = tomllib.load(fh)["run"]
    base = cfg.parent
    out_dir = (base / run["output_dir"]).resolve()
    var_dir = Path(a.variants_dir).resolve() if a.variants_dir else variants_dir(cfg)
    pdir = (Path(a.out) if a.out else out_dir / "figures") / "variants_panels"
    pdir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(FONT):
        for m in run["models"]:
            vp_path = var_dir / m / run["weights"] / "variants_points.csv"
            if not vp_path.exists():
                raise SystemExit(f"{vp_path} fehlt; --variants-dir angeben")
            print(m)
            panel(*load(out_dir, var_dir, m, run["weights"]), pdir / f"variants_{slug(m)}")
        legend(pdir / "variants_legend")
    print(f"geschrieben nach {pdir.resolve()}")
