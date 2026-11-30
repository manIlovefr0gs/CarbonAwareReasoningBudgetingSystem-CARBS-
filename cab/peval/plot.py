"""Figure: accuracy over CO2 on the test questions in the evaluation year."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def front_figure(front, points, title, path):
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(front["test_co2_mg"], front["test_acc"], color="black", lw=1, label="policies along λ (built on train)")

    system = points[points["tau"].notna()]
    ax.errorbar(system["co2_mg"], system["test_acc"],
                yerr=[system["test_acc"] - system["acc_lo"], system["acc_hi"] - system["test_acc"]],
                fmt="o", color="#ff7f0e", capsize=3, zorder=5, label="read-off points (τ chosen on train, 95% CI)")
    for _, p in system.iterrows():
        ax.annotate(f"τ = {p['tau']:g}", (p["co2_mg"], p["test_acc"]), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color="#ff7f0e")

    single = points[points["punkt"].str.startswith("budget")]
    ax.scatter(single["co2_mg"], single["test_acc"], s=40, marker="s", facecolors="none", edgecolors="#1f77b4",
               zorder=4, label="single fixed budget")
    for _, b in single.iterrows():
        ax.annotate(b["punkt"].split()[1], (b["co2_mg"], b["test_acc"]), textcoords="offset points",
                    xytext=(4, -10), fontsize=7, color="#1f77b4")

    natural = points[points["punkt"] == "natural"].iloc[0]
    ax.errorbar([natural["co2_mg"]], [natural["test_acc"]],
                yerr=[[natural["test_acc"] - natural["acc_lo"]], [natural["acc_hi"] - natural["test_acc"]]],
                fmt="D", color="gray", markeredgecolor="black", capsize=3, zorder=6, label="natural (attributed energy)")
    if "co2_mg_window" in points.columns:
        ax.plot([natural["co2_mg"], natural["co2_mg_window"]], [natural["test_acc"]] * 2, color="gray", lw=1)
        ax.scatter([natural["co2_mg_window"]], [natural["test_acc"]], marker="D", s=50, facecolors="none",
                   edgecolors="black", zorder=6, label="natural (scaled to measured window energy)")

    oracle = points[points["punkt"] == "oracle"].iloc[0]
    ax.scatter([oracle["co2_mg"]], [oracle["test_acc"]], marker="*", s=160, color="#2ca02c", edgecolors="black",
               zorder=6, label="hindsight oracle")

    ax.set_xscale("log")
    ax.grid(alpha=0.25, which="both")
    ax.set_xlabel("Expected emissions per request [mg CO$_2$eq], evaluation year")
    ax.set_ylabel("Accuracy on test questions")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
