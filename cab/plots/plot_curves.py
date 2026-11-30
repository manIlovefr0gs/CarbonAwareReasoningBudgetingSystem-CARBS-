"""
Without arguments the command reads configs/eval/DE.toml:
  [run] policies_dir  -> <policies_dir>/<model>/<weights>/frontier.csv
  [run] models        -> models and order
  [run] output_dir    -> figures to <output_dir>/figures/<weights>
"""
import argparse
import tomllib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator
from cab.plots import DEFAULT_CONFIG

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
MARKERS = ["o", "s", "^"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LEVEL_SOURCE = {0: "GSM8K", 1: "MATH-500", 2: "MATH-500", 3: "MATH-500", 4: "MATH-500", 5: "MATH-500", 6: "AIME"}
REQUIRED = ["level", "budget", "n", "acc", "acc_se", "energy_kwh", "think_tokens", "on_front", "on_hull"]
J_PER_KWH = 3.6e6


def load(spec):
    name, path = spec.split("=", 1)
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}")
    for c in ("on_front", "on_hull"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    df["energy_j"] = df["energy_kwh"] * J_PER_KWH
    return name, df.sort_values(["level", "budget"]).reset_index(drop=True)


def check(name, df):
    """Consistency checks; returns a list of problems (empty = fine)."""
    problems = []
    if df.duplicated(["level", "budget"]).any():
        problems.append("duplicate (level, budget) rows")
    if (df["on_hull"] & ~df["on_front"]).any():
        problems.append("hull vertex that is not on the front")
    if (df["think_tokens"] != df["budget"]).any():
        problems.append("think_tokens differs from budget")
    per_level = df.groupby("level")["budget"].nunique()
    if per_level.nunique() != 1:
        problems.append(f"levels have different numbers of budgets: {per_level.to_dict()}")
    if df.groupby("level")["n"].nunique().max() != 1:
        problems.append("n varies within a level")
    return problems


def summarize(name, df):
    rows = []
    for level, g in df.groupby("level"):
        hull = g[g["on_hull"]]
        top = hull.sort_values("energy_kwh").iloc[-1]  # most accurate selectable budget
        rows.append({
            "model": name, "level": int(level), "n_train": int(g["n"].iloc[0]),
            "acc_smallest_budget": round(float(g.sort_values("budget")["acc"].iloc[0]), 4),
            "acc_max_selectable": round(float(top["acc"]), 4), "se_at_max": round(float(top["acc_se"]), 4),
            "budget_at_max": int(top["budget"]),
            "n_budgets": int(len(g)), "n_selectable": int(len(hull)),
            "n_front_not_selectable": int((g["on_front"] & ~g["on_hull"]).sum()),
            "n_dominated": int((~g["on_front"]).sum()),
            "selectable_budgets": " ".join(str(int(b)) for b in hull["budget"]),
        })
    return pd.DataFrame(rows)


def energy_by_budget(df):
    """Mean over levels (equal weight) and the largest relative spread across levels."""
    g = df.groupby("budget")["energy_j"]
    out = pd.DataFrame({"energy_j": g.mean(), "rel_spread": (g.max() - g.min()) / g.mean()})
    out["j_per_token"] = out["energy_j"] / out.index
    out["ratio"] = out["j_per_token"] / out["j_per_token"].iloc[0]
    return out


def tick_label(b):
    return f"{b // 1000}K" if b >= 1000 else str(b)


def style_axis(ax):
    ax.set_facecolor("white")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=7, length=2.5, width=0.6)
    ax.minorticks_off()


def slug(name):
    return name.replace("R1-Distill-", "").lower()


ACC_LINE_COLOR, ACC_DOT_COLOR = "#7cc4e2", "#3d9fc9"
ENERGY_LINE, ENERGY_DOT = "#e9aa76", "#d27f3c"
ACC_TEXT, ENERGY_TEXT = "#3b7fa0", "#b06a2c"     
GRID, FRAME, TEXT = "#ebebeb", "#dcdcdc", "#333333"


def load_natural(results_dir, model):
    """Natural reasoning (Baseline runs) per level on the training questions: accuracy and mean thinking tokens."""
    items = pd.read_json(results_dir / "items.jsonl", lines=True)
    train = items.loc[items["split"] == "train", ["sample_id", "level"]]
    files = sorted((results_dir / model).glob("*/Baseline*.jsonl"))
    if not files:
        return None
    runs = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
    runs = runs.drop(columns=["level"], errors="ignore").merge(train, on="sample_id")
    runs["think_tokens"] = runs["gen_tokens"] - runs["answer_tokens"]
    return runs.groupby("level").agg(acc=("correct", "mean"), think_tokens=("think_tokens", "mean"), n=("correct", "size"))


def fig_accuracy_panels(models, out, naturals=None):
    pdir = out / "accuracy_panels"
    pdir.mkdir(parents=True, exist_ok=True)
    xt = [128, 512, 1024, 2000, 4000, 8000, 16000]  
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]}):
        for name, df in models:
            nat = (naturals or {}).get(name)
            e_top = df["energy_j"].max() / 1000 * 1.05
            for level in sorted(df["level"].unique()):
                g = df[df["level"] == level].sort_values("budget")
                acc = 100 * g["acc"]
                fig, ax = plt.subplots(figsize=(2.55, 1.6))
                ax.set_facecolor("white")
                ax.grid(True, color=GRID, linewidth=0.6)
                ax.set_axisbelow(True)
                for side in ax.spines.values():
                    side.set_color(FRAME)
                    side.set_linewidth(0.6)
                nat_row = nat.loc[level] if nat is not None and level in nat.index else None
                ax.set_xscale("log", base=2)
                ax.set_xticks(xt)
                ax.set_xticklabels([tick_label(b) for b in xt])
                ax.xaxis.set_minor_locator(NullLocator())
                x_hi = 21000 if nat_row is None else max(21000, 1.15 * nat_row["think_tokens"])
                ax.set_xlim(100, x_hi)
                low = acc.min() if nat_row is None else min(acc.min(), 100 * nat_row["acc"])
                lo = max(0, 10 * int((low - 5) // 10))
                step = 20 if lo == 0 else 10
                ax.set_ylim(lo, 100)
                ax.set_yticks(range(lo, 101, step))
                ax.tick_params(colors=TEXT, labelsize=6, length=0, pad=2)
                ax.tick_params(axis="y", labelcolor=ACC_TEXT)
                ax.set_xlabel("Reasoning budget (thinking tokens)", fontsize=7, color=TEXT, labelpad=1)
                ax.set_ylabel("Accuracy (%)", fontsize=7, color=ACC_TEXT, labelpad=2)
                ax2 = ax.twinx()
                ax2.plot(g["budget"], g["energy_j"] / 1000, color=ENERGY_LINE, linewidth=0.9, zorder=2)
                ax2.scatter(g["budget"], g["energy_j"] / 1000, s=13, color=ENERGY_DOT, linewidths=0, zorder=3)
                ax2.set_ylim(0, e_top)
                ax2.yaxis.set_major_locator(MaxNLocator(5))
                ax2.tick_params(colors=ENERGY_TEXT, labelsize=6, length=0, pad=2)
                ax2.set_ylabel("Energy per question (kJ)", fontsize=7, color=ENERGY_TEXT, labelpad=3)
                for side in ax2.spines.values():
                    side.set_color(FRAME)
                    side.set_linewidth(0.6)
                # layers: ax (grid, axes) < ax2 (energy) < ax3 (accuracy)
                ax3 = ax.twinx()
                ax3.plot(g["budget"], acc, color=ACC_LINE_COLOR, linewidth=0.9, zorder=2)
                ax3.scatter(g["budget"], acc, s=13, color=ACC_DOT_COLOR, linewidths=0, zorder=3)
                if nat_row is not None:
                    ax3.scatter([nat_row["think_tokens"]], [100 * nat_row["acc"]], marker="*", s=40,
                                color="black", linewidths=0, zorder=4)
                ax3.set_ylim(ax.get_ylim())
                ax3.yaxis.set_visible(False)
                for side in ax3.spines.values():
                    side.set_visible(False)
                ax2.set_zorder(ax.get_zorder() + 1)
                ax3.set_zorder(ax.get_zorder() + 2)
                fig.tight_layout(pad=0.2)
                for ext in ("svg", "png"):
                    fig.savefig(pdir / f"{slug(name)}_level{int(level)}.{ext}", dpi=300, facecolor="white")
                plt.close(fig)


def fig_energy(models, out):
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    style_axis(ax)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    for (name, df), color, marker in zip(models, COLORS, MARKERS):
        e = energy_by_budget(df)
        ax.plot(e.index, e["ratio"], color=color, linewidth=1.5, marker=marker, markersize=4.6,
                markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.7, label=name,
                solid_capstyle="round", solid_joinstyle="round")
        ax.annotate(f"{e['ratio'].iloc[-1]:.2f}", (e.index[-1], e["ratio"].iloc[-1]), xytext=(5, 0),
                    textcoords="offset points", fontsize=7, color=INK2, va="center")
    ax.set_xscale("log")
    xticks = [128, 512, 2000, 8000, 16000]
    ax.set_xticks(xticks)
    ax.set_xticklabels([tick_label(b) for b in xticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(100, 30000)
    top = max(energy_by_budget(df)["ratio"].max() for _, df in models)
    upper = max(2.0, 0.5 * -(-top // 0.5))  # next multiple of 0.5 above the largest ratio
    ax.set_ylim(0.95, upper + 0.05)
    ax.set_yticks([1.0 + 0.5 * i for i in range(int(round((upper - 1.0) / 0.5)) + 1)])
    ax.set_xlabel("Reasoning budget in thinking tokens (log scale)", fontsize=8, color=INK2)
    ax.set_ylabel("Energy per thinking token\nrelative to budget 128", fontsize=8, color=INK2)
    ax.legend(loc="upper left", frameon=False, fontsize=7, labelcolor=INK2, handlelength=1.8)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(out / f"fig_energy_per_token.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


DISPLAY = {"r1-distill-qwen-1.5b": "R1-Distill-Qwen-1.5B",
           "r1-distill-qwen-7b": "R1-Distill-Qwen-7B",
           "r1-distill-llama-8b": "R1-Distill-Llama-8B"}


def from_config(path):
    """Models and output folder from the config; relative paths are relative to the folder of the file."""
    with open(path, "rb") as f:
        run = tomllib.load(f)["run"]
    base = path.parent
    pol = (base / run["policies_dir"]).resolve()
    specs = [f"{DISPLAY.get(m, m)}={pol / m / run['weights'] / 'frontier.csv'}" for m in run["models"]]
    return specs, (base / run["output_dir"]).resolve() / "figures" / run["weights"], (base / run["results_dir"]).resolve()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--model", action="append", help='"Name=path/to/frontier.csv"; overrides [run] models')
    ap.add_argument("--out", help="overrides <output_dir>/figures/<weights>")
    args = ap.parse_args(argv)
    specs, out, results_dir = [], None, None
    if not (args.model and args.out):
        cfg = Path(args.config)
        if not cfg.exists():
            raise SystemExit(f"{cfg} nicht gefunden; --config angeben oder --model und --out setzen")
        specs, out, results_dir = from_config(cfg)
    specs = args.model or specs
    out = Path(args.out) if args.out else out
    if len(specs) > len(COLORS):
        raise SystemExit("at most three models")
    for sp in specs:
        if not Path(sp.split("=", 1)[1]).exists():
            raise SystemExit(f"nicht gefunden: {sp}")
    out.mkdir(parents=True, exist_ok=True)
    models = [load(sp) for sp in specs]

    pd.set_option("display.width", 220)
    summaries = []
    for name, df in models:
        print(f"\n==================== {name}")
        problems = check(name, df)
        print("checks:", "ok" if not problems else "; ".join(problems))
        budgets = sorted(df["budget"].unique())
        print(f"budgets: {len(budgets)} ({budgets[0]}-{budgets[-1]}) | training questions: {int(df.groupby('level')['n'].first().sum())}")
        s = summarize(name, df)
        summaries.append(s)
        print(s.drop(columns=["model"]).to_string(index=False))
        print(f"most accurate policy, mean over levels (weight 1/{len(s)}): {s['acc_max_selectable'].mean():.4f}")
        print(f"selectable {int(s['n_selectable'].sum())} of {int(s['n_budgets'].sum())} level-budget pairs | "
              f"on the front but not selectable {int(s['n_front_not_selectable'].sum())} | dominated {int(s['n_dominated'].sum())}")
        e = energy_by_budget(df)
        print("energy per request (J, mean over levels), J per thinking token, ratio to the smallest budget,")
        print("largest relative spread across levels:")
        print(e.round({"energy_j": 1, "j_per_token": 4, "ratio": 3, "rel_spread": 5}).to_string())
    pd.concat(summaries).to_csv(out / "curves_summary.csv", index=False)
    naturals = {}
    if results_dir is not None:
        slugs = {v: k for k, v in DISPLAY.items()}
        for name, _ in models:
            nat = load_natural(results_dir, slugs.get(name, name))
            if nat is None:
                print(f"{name}: keine Baseline-Läufe gefunden, kein natural-Stern")
            else:
                naturals[name] = nat
                print(f"{name} natural:\n{nat.round(3).to_string()}")
    if naturals:        # the values behind the natural-reasoning stars; "measured" = judged on the whole answer
        table = pd.concat([nat.reset_index().assign(model=name, judgment="measured") for name, nat in naturals.items()])
        table[["model", "level", "n", "acc", "think_tokens", "judgment"]].to_csv(out / "curves_natural.csv", index=False)
    fig_accuracy_panels(models, out, naturals)
    fig_energy(models, out)
    print(f"\nwritten to {out.resolve()}")
