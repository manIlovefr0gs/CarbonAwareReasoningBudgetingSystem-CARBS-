"""Figures and tables of the thesis.

Usage:  python main.py plots <name> [arguments of the script]
Help:   python main.py plots <name> --help
"""
import importlib
import sys

# name -> module with a function main(argv)
PLOTS = {
    "curves": "cab.plots.plot_curves",
    "main_result": "cab.plots.plot_main_result",
    "savings": "cab.plots.plot_savings",
    "split": "cab.plots.plot_split",
    "cost": "cab.plots.measurement_cost",
    "grids": "cab.plots.plot_grids",
    "variants": "cab.plots.plot_variants",
    "weights": "cab.plots.plot_weights",
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in PLOTS:
        sys.exit("Aufruf: python main.py plots <" + "|".join(PLOTS) + "> [argumente]")
    importlib.import_module(PLOTS[argv[0]]).main(argv[1:])
