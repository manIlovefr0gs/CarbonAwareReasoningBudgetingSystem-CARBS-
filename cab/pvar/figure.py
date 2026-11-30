"""Figure: the fronts of all variants, accuracy over CO₂ on the test questions in the evaluation year."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TEXT = "#333333"
GRAY = "#777777"
# color, marker and line per variant; the colors (Okabe-Ito) stay distinguishable with color vision deficiency
STYLE = {"full system": ("#D55E00", "o", "-"), "difficulty-only": ("#0072B2", "^", "--"),
         "carbon-only": ("#009E73", "v", "-."), "fixed budget": ("#000000", "s", ":")}


def variants_figure(results, variant_points, references, title, path):
    """Fronts (line), operating points with 95 % interval (marker) and the reference points natural, Oracle and
    every single budget."""
    fig, ax = plt.subplots(figsize=(9, 6))
    handles = []
    for name, v in results.items():
        color, marker, line = STYLE[name]
        ax.plot(v["front"]["test_co2_mg"], v["front"]["test_acc"], color=color, ls=line, lw=1.5)
        chosen = variant_points[(variant_points["variante"] == name) & variant_points["erreicht"]]
        ax.errorbar(chosen["co2_mg"], chosen["test_acc"],
                    yerr=[chosen["test_acc"] - chosen["acc_lo"], chosen["acc_hi"] - chosen["test_acc"]],
                    fmt=marker, color=color, ms=7, mec="white", mew=1, elinewidth=1, capsize=3, zorder=5)
        handles.append(Line2D([], [], color=color, ls=line, marker=marker, label=name))

    single = references[references["punkt"].str.startswith("budget")]
    handles.append(ax.scatter(single["co2_mg"], single["test_acc"], s=40, marker="s", facecolors="none",
                              edgecolors=GRAY, zorder=4, label="single fixed budget"))
    for _, b in single.iterrows():
        ax.annotate(b["punkt"].split()[1], (b["co2_mg"], b["test_acc"]), textcoords="offset points",
                    xytext=(4, -10), fontsize=7, color=TEXT)

    natural = references[references["punkt"] == "natural"].iloc[0]
    bar = [[natural["test_acc"] - natural["acc_lo"]], [natural["acc_hi"] - natural["test_acc"]]]
    handles.append(ax.errorbar([natural["co2_mg"]], [natural["test_acc"]], yerr=bar, fmt="D", color=GRAY,
                               markeredgecolor="black", capsize=3, zorder=6, label="natural (attributed energy)"))
    if "co2_mg_window" in references.columns:
        ax.plot([natural["co2_mg"], natural["co2_mg_window"]], [natural["test_acc"]] * 2, color=GRAY, lw=1)
        handles.append(ax.scatter([natural["co2_mg_window"]], [natural["test_acc"]], marker="D", s=50,
                                  facecolors="none", edgecolors="black", zorder=6,
                                  label="natural (scaled to measured window energy)"))

    oracle = references[references["punkt"] == "oracle"].iloc[0]
    handles.append(ax.scatter([oracle["co2_mg"]], [oracle["test_acc"]], marker="*", s=180, color="white",
                              edgecolors="black", zorder=6, label="hindsight oracle"))

    ax.set_xscale("log")
    ax.grid(alpha=0.25, which="both")
    ax.set_xlabel("Expected emissions per request [mg CO$_2$eq], evaluation year")
    ax.set_ylabel("Accuracy on test questions")
    ax.set_title(title, fontsize=10)
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
