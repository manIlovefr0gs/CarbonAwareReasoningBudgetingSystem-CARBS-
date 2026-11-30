"""
  python main.py plots split
  python main.py plots split --out figures
"""
import argparse
import math
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, MultipleLocator
from cab.plots import DEFAULT_CONFIG

POINT, REF, GRID, FRAME, ZERO = "#3b7fa0", "#333333", "#ebebeb", "#dcdcdc", "#b0b0b0"
TAUS = (1, 2, 5, 10)
STEP = 25        # spacing of the grid lines in percent
WIDTH = 0.36     # bar width in units of the categories
FONT = {"font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]}


def slug(model_id):
    return model_id.replace("r1-distill-", "")


def load(out_dir, model_id, weights):
    p = pd.read_csv(out_dir / model_id / weights / "points.csv").set_index("punkt")
    nat = p.loc["natural"]
    ci = nat.co2_mg / nat.energy_j                      # mean CI in mg per joule
    d = {"natural": float(nat.co2_mg), "ci_g_kwh": float(ci * 3600), "points": {}, "rows": []}
    print(f"  natural reasoning {d['natural']:.2f} mg je Anfrage, mittlere CI {d['ci_g_kwh']:.2f} g/kWh")
    for t in TAUS:
        s = p.loc[f"System τ={t}"]
        control = float(s.energy_j * ci)                # same energy, mean CI
        full = float(s.co2_mg)
        d["points"][t] = dict(control=(control / d["natural"] - 1) * 100, full=(full / d["natural"] - 1) * 100)
        d["rows"].append(dict(model=model_id, tau=t, mean_ci_g_kwh=d["ci_g_kwh"], natural_mg=d["natural"],
                              control_mg=control, full_mg=full, control_vs_natural_pct=d["points"][t]["control"],
                              full_vs_natural_pct=d["points"][t]["full"],
                              full_vs_control_pct=(full / control - 1) * 100))    # one row of split.csv
        print(f"  tau={t:>2}: Kontrolle {control:7.2f} mg ({d['points'][t]['control']:+6.1f} %), "
              f"full system {full:7.2f} mg ({d['points'][t]['full']:+6.1f} %), "
              f"full system gegenueber Kontrolle {(full / control - 1) * 100:+5.1f} %")
    return d


def limits(data):
    """Shared axis limits for all models, determined from the data."""
    vals = [0.0] + [v for d in data.values() for q in d["points"].values() for v in q.values()]
    return STEP * math.floor((min(vals) - 2) / STEP), STEP * math.ceil((max(vals) + 2) / STEP)


def panel(d, path, ylim):
    nat = d["natural"]
    fig, ax = plt.subplots(figsize=(2.45, 1.9))
    ax.set_facecolor("white")
    ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(FRAME); s.set_linewidth(0.6)
    ax.axhline(0, color=ZERO, linewidth=0.7, zorder=1)                # natural reasoning
    xs = range(len(TAUS))
    ax.bar([x - WIDTH / 2 for x in xs], [d["points"][t]["control"] for t in TAUS], WIDTH, facecolor="white",
           edgecolor=REF, linewidth=0.7, zorder=3)
    ax.bar([x + WIDTH / 2 for x in xs], [d["points"][t]["full"] for t in TAUS], WIDTH, facecolor=POINT,
           edgecolor=POINT, linewidth=0.7, zorder=3)
    ax.set_xlim(-0.6, len(TAUS) - 0.4)
    ax.set_ylim(*ylim)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([str(t) for t in TAUS])
    ax.yaxis.set_major_locator(MultipleLocator(STEP))
    ax.tick_params(colors=REF, labelsize=6, length=0, pad=2)
    ax.set_xlabel("Permissible loss τ (pp)", fontsize=7, color=REF, labelpad=1)
    ax.set_ylabel("Emissions vs. natural reasoning (%)", fontsize=7, color=REF, labelpad=2)
    # right axis: the same values as emissions in mg per request. The ticks show where the round
    # values are, because they are not on the grid lines of the left axis.
    sec = ax.secondary_yaxis("right", functions=(lambda p: nat * (1 + p / 100), lambda m: (m / nat - 1) * 100))
    sec.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    sec.tick_params(labelcolor=REF, labelsize=6, length=2.5, width=0.6, color=ZERO, pad=2)
    sec.spines["right"].set_color(FRAME); sec.spines["right"].set_linewidth(0.6)
    sec.set_ylabel("Emissions per request (mg CO$_2$eq)", fontsize=7, color=REF, labelpad=2)
    fig.tight_layout(pad=0.2)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def legend(path):
    h = [Patch(facecolor="white", edgecolor=REF, linewidth=0.7, label="Control (same energy, mean CI)"),
         Patch(facecolor=POINT, edgecolor=POINT, linewidth=0.7, label="Full system")]
    fig = plt.figure(figsize=(7.2, 0.3))
    fig.legend(handles=h, loc="center", ncol=len(h), frameon=False, fontsize=6.5, labelcolor=REF,
               columnspacing=1.6, handletextpad=0.5, handlelength=1.2, handleheight=0.9)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", help="overrides <output_dir>/figures/<weights>")
    a = ap.parse_args(argv)
    cfg = Path(a.config)
    if not cfg.exists():
        raise SystemExit(f"{cfg} nicht gefunden; --config angeben")
    with open(cfg, "rb") as fh:
        run = tomllib.load(fh)["run"]
    out_dir = (cfg.parent / run["output_dir"]).resolve()
    pdir = (Path(a.out) if a.out else out_dir / "figures" / run["weights"]) / "split_panels"
    pdir.mkdir(parents=True, exist_ok=True)
    data = {}
    for m in run["models"]:
        print(m)
        data[m] = load(out_dir, m, run["weights"])
    cis = [d["ci_g_kwh"] for d in data.values()]
    if max(cis) - min(cis) > 1e-6 * max(cis):
        raise SystemExit("ABBRUCH: Die Modelle liefern verschiedene Werte fuer die mittlere CI "
                         f"({', '.join(f'{c:.4f}' for c in cis)} g/kWh). natural reasoning wird dann nicht "
                         "mit dem Jahresmittel bewertet, und die Kontrolle laesst sich so nicht berechnen.")
    ylim = limits(data)
    # the values behind the bars, next to the folder with the panels
    pd.DataFrame([r for d in data.values() for r in d["rows"]]).to_csv(pdir.parent / "split.csv", index=False)
    with plt.rc_context(FONT):
        for m, d in data.items():
            panel(d, pdir / f"split_{slug(m)}", ylim)
        legend(pdir / "split_legend")
    print(f"geschrieben nach {pdir.resolve()}")
