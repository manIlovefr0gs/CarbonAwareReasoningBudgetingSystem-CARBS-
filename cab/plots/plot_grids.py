"""
Without arguments the command reads configs/eval/DE.toml:
models and weighting from [run], the countries and the target folder from [grids].
The results of a country are next to the target folder (<output_dir>/../<country>),
the figures go directly into [grids] output_dir (outputs/evaluation/grids).

  python main.py plots grids
  python main.py plots grids --tau 5
  python main.py plots grids --grids DE FR --single-color --out figures
"""
import argparse
import math
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from cab.plots import DEFAULT_CONFIG

POINT, REF, GRID, FRAME, ZERO = "#3b7fa0", "#333333", "#ebebeb", "#dcdcdc", "#b0b0b0"
GRID_COLORS = {"PL": "#9c4238", "DE": POINT, "FR": "#bd8a24"}     # color per grid; DE as in the other figures
EDGE = 0.9       # edge width of the bars
NAMES = {"r1-distill-qwen-1.5b": "Qwen-1.5B", "r1-distill-qwen-7b": "Qwen-7B", "r1-distill-llama-8b": "Llama-8B"}
STEP = 25        # spacing of the grid lines in percent
WIDTH = 0.36     # bar width in units of the categories
SIZE = (2.45, 1.9)
FONT = {"font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]}


def slug(model_id):
    return model_id.replace("r1-distill-", "")


def signed(v):
    return f"{v:+.1f}".replace("-", "−")


def read_config(path, wanted):
    """[run] and [grids] -> ([run], target folder of the figures, [(country, results folder)]).
    The results folder of a country is next to the target folder: <output_dir>/../<country>.
    wanted replaces countries (selection and order). Relative paths are relative to the folder of the config."""
    path = path.resolve()
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    grids = cfg.get("grids", {})
    missing = [k for k in ("countries", "output_dir") if k not in grids]
    if missing:
        raise SystemExit(f"{path}: in [grids] fehlt {', '.join(missing)} "
                         '(countries = ["PL", "DE", "FR"], output_dir = "../evaluation_output/grids")')
    names = wanted or grids["countries"]
    if not names or len(set(names)) != len(names):
        raise SystemExit(f"ABBRUCH: mindestens ein Land, jedes nur einmal ({', '.join(names)})")
    out = (path.parent / grids["output_dir"]).resolve()
    return cfg["run"], out, [(n, out.parent / n) for n in names]


def load(out_dir, model_id, weights, tau):
    path = out_dir / model_id / weights / "points.csv"
    if not path.exists():
        raise SystemExit(f"{path} fehlt; zuerst die Auswertung fuer dieses Netz ausfuehren")
    p = pd.read_csv(path).set_index("punkt")
    key = f"System τ={tau}"
    if key not in p.index:
        raise SystemExit(f"{path}: Ablesepunkt tau={tau} fehlt")
    nat, s = p.loc["natural"], p.loc[key]
    ci = nat.co2_mg / nat.energy_j                      # mean CI in mg per joule
    control = float(s.energy_j * ci)                    # same energy, mean CI
    full = float(s.co2_mg)
    return dict(natural=float(nat.co2_mg), ci_g_kwh=float(ci * 3600), control_mg=control, full_mg=full,
                control=(control / nat.co2_mg - 1) * 100, full=(full / nat.co2_mg - 1) * 100,
                acc=float(s.diff_natural_pp), lo=float(s.diff_natural_lo), hi=float(s.diff_natural_hi))


def axes(names):
    fig, ax = plt.subplots(figsize=SIZE)
    ax.set_facecolor("white")
    ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(FRAME); s.set_linewidth(0.6)
    ax.axhline(0, color=ZERO, linewidth=0.7, zorder=1)                # natural reasoning
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.tick_params(colors=REF, labelsize=6, length=0, pad=2)
    ax.set_xlabel("Power grid", fontsize=7, color=REF, labelpad=1)
    return fig, ax


def save(fig, path):
    fig.tight_layout(pad=0.2)
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def emissions(rows, names, colors, edges, path, ylim):
    fig, ax = axes(names)
    xs = range(len(names))
    ax.bar([x - WIDTH / 2 for x in xs], [r["control"] for r in rows], WIDTH, color="white", edgecolor=edges,
           linewidth=EDGE, zorder=3)
    ax.bar([x + WIDTH / 2 for x in xs], [r["full"] for r in rows], WIDTH, color=colors, edgecolor=colors,
           linewidth=EDGE, zorder=3)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MultipleLocator(STEP))
    ax.set_ylabel("Emissions vs. natural reasoning (%)", fontsize=7, color=REF, labelpad=2)
    save(fig, path)


def accuracy(rows, names, colors, path, lim):
    fig, ax = axes(names)
    for i, r in enumerate(rows):
        ax.errorbar(i, r["acc"], yerr=[[r["acc"] - r["lo"]], [r["hi"] - r["acc"]]], fmt="o", ms=4.2,
                    color=colors[i], mec="white", mew=0.4, elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=4)
        ax.annotate(signed(r["acc"]), (i, r["acc"]), xytext=(5, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=6, color=REF, zorder=5)
    ax.set_ylim(-lim, lim)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.set_ylabel("Accuracy difference (pp)", fontsize=7, color=REF, labelpad=2)
    save(fig, path)


def legend(path, colors, edges):
    pairs = list(dict.fromkeys(zip(colors, edges)))     # one pair, or one per grid
    h = [tuple(Patch(facecolor="white", edgecolor=e, linewidth=EDGE) for _, e in pairs),
         tuple(Patch(facecolor=c, edgecolor=c, linewidth=EDGE) for c, _ in pairs)]
    cols = pairs
    fig = plt.figure(figsize=(7.2, 0.3))
    fig.legend(h, ["Control (same energy, mean CI)", "Full system"], loc="center", ncol=len(h), frameon=False,
               fontsize=6.5, labelcolor=REF, columnspacing=1.6, handletextpad=0.5, handlelength=1.2 * len(cols),
               handleheight=0.9, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)})
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def legend_accuracy(path, colors):
    cols = list(dict.fromkeys(colors))                  # one color, or one per grid
    dots = tuple(Line2D([], [], linestyle="none", marker="o", ms=4.2, color=c, mec="white", mew=0.4) for c in cols)
    line, blank = Line2D([], [], color=REF, linewidth=0.7), Line2D([], [], linestyle="none")
    interval = (*[blank] * (len(cols) - 1), line)       # line as long as one symbol, right before the text
    h = [dots, interval]
    fig = plt.figure(figsize=(7.2, 0.3))
    fig.legend(h, ["Full system", "95% interval"], loc="center", ncol=len(h), frameon=False, fontsize=6.5,
               labelcolor=REF, columnspacing=1.6, handletextpad=0.5, handlelength=1.2 * len(cols),
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)})
    for ext in ("svg", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="config with [run] and [grids] "
                    "(default: configs/eval/DE.toml)")
    ap.add_argument("--grids", nargs="+", metavar="LAND",
                    help="replaces [grids] countries (default: countries and order of the config)")
    ap.add_argument("--tau", type=int, default=2, choices=(1, 2, 5, 10), help="operating point (default: 2)")
    ap.add_argument("--single-color", action="store_true", help="uniform blue instead of one color per grid")
    ap.add_argument("--out", help="overrides [grids] output_dir")
    a = ap.parse_args(argv)

    cfg = Path(a.config)
    if not cfg.is_file():
        raise SystemExit(f"{cfg} nicht gefunden; --config angeben")
    run, grid_out, grids = read_config(cfg, a.grids)
    names = [n for n, _ in grids]
    models, weights = run["models"], run["weights"]
    if a.single_color:
        colors, edges = [POINT] * len(names), [REF] * len(names)
    else:
        missing = [n for n in names if n not in GRID_COLORS]
        if missing:
            raise SystemExit(f"ABBRUCH: keine Farbe fuer {', '.join(missing)}; in GRID_COLORS eintragen "
                             "oder --single-color verwenden")
        colors = [GRID_COLORS[n] for n in names]
        edges = colors                                  # control: edge in the color of its grid

    data = {m: [] for m in models}                       # model -> rows in the order of the grids
    print(f"Ablesepunkt tau={a.tau}; Emissionen in mg je Anfrage, Prozent gegenueber natural reasoning im selben Netz")
    for name, out_dir in grids:
        rows = [load(out_dir, m, weights, a.tau) for m in models]
        cis = [r["ci_g_kwh"] for r in rows]
        if max(cis) - min(cis) > 1e-6 * max(cis):
            raise SystemExit(f"ABBRUCH: Die Modelle liefern fuer {name} verschiedene Werte fuer die mittlere CI "
                             f"({', '.join(f'{c:.4f}' for c in cis)} g/kWh). natural reasoning wird dann nicht "
                             "mit dem Jahresmittel bewertet, und die Kontrolle laesst sich so nicht berechnen.")
        print(f"{name}: mittlere CI {cis[0]:.2f} g/kWh")
        for m, r in zip(models, rows):
            data[m].append(r)
            print(f"  {NAMES.get(m, m):<10} natural {r['natural']:7.2f} mg | Kontrolle {r['control_mg']:7.2f} mg "
                  f"({r['control']:+6.1f} %) | full system {r['full_mg']:7.2f} mg ({r['full']:+6.1f} %) | "
                  f"full system gegenueber Kontrolle {(r['full_mg'] / r['control_mg'] - 1) * 100:+5.1f} % | "
                  f"Genauigkeit {r['acc']:+5.1f} pp [{r['lo']:+5.1f}; {r['hi']:+5.1f}]")

    vals = [0.0] + [r[k] for rows in data.values() for r in rows for k in ("control", "full")]
    ylim = (STEP * math.floor((min(vals) - 2) / STEP), STEP * math.ceil((max(vals) + 2) / STEP))
    lim = 5 * math.ceil((max(max(abs(r["lo"]), abs(r["hi"])) for rows in data.values() for r in rows) + 1.5) / 5)

    pdir = Path(a.out) if a.out else grid_out
    pdir.mkdir(parents=True, exist_ok=True)
    # the values behind the figures: one row per grid and model
    table = [dict(grid=n, model=m, tau=a.tau, mean_ci_g_kwh=r["ci_g_kwh"], natural_mg=r["natural"],
                  control_mg=r["control_mg"], full_mg=r["full_mg"], saving_mg=r["natural"] - r["full_mg"],
                  control_vs_natural_pct=r["control"], full_vs_natural_pct=r["full"],
                  full_vs_control_pct=(r["full_mg"] / r["control_mg"] - 1) * 100,
                  acc_vs_natural_pp=r["acc"], acc_lo_pp=r["lo"], acc_hi_pp=r["hi"])
             for m, rows in data.items() for n, r in zip(names, rows)]
    pd.DataFrame(table).to_csv(pdir / f"grid_tau{a.tau}.csv", index=False)
    with plt.rc_context(FONT):
        for m, rows in data.items():
            emissions(rows, names, colors, edges, pdir / f"grid_tau{a.tau}_emissions_{slug(m)}", ylim)
            accuracy(rows, names, colors, pdir / f"grid_tau{a.tau}_accuracy_{slug(m)}", lim)
        legend(pdir / "grid_legend", colors, edges)
        legend_accuracy(pdir / "grid_legend_accuracy", colors)
    print(f"geschrieben nach {pdir.resolve()}")
