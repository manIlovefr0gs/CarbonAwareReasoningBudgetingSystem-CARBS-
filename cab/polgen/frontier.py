"""Measured curve per level: support points, Pareto front and upper concave hull.

The measured curve does not depend on the CI, because c_k > 0 only stretches the energy axis.
"""
import numpy as np
import pandas as pd


def support_points(grid):
    """Means per level and budget with the standard error of the accuracy."""
    sp = grid.groupby(["level", "budget"]).agg(
        n=("correct", "size"), acc=("correct", "mean"), acc_se=("correct", "sem"),
        energy_kwh=("energy_kwh", "mean"), think_tokens=("think_tokens", "mean")).reset_index()
    sp["level"] = sp["level"].astype(int)
    sp["budget"] = sp["budget"].astype(int)
    return sp.sort_values(["level", "budget"]).reset_index(drop=True)


def pareto_front(energy, acc):
    """Non-dominated points (low energy, high accuracy), in ascending order of energy.

    At equal accuracy only the cheaper point stays.
    """
    front = []
    best = -1.0
    for i in np.lexsort((-acc, energy)):
        if acc[i] > best + 1e-12:
            front.append(int(i))
            best = acc[i]
    return front


def upper_hull(energy, acc):
    """Hull vertices of the upper concave hull of a front whose points are sorted by energy."""
    def slope(i, j):
        return (acc[j] - acc[i]) / (energy[j] - energy[i])

    hull = []
    for i in range(len(energy)):
        while len(hull) >= 2 and slope(hull[-2], hull[-1]) <= slope(hull[-1], i) * (1 + 1e-9):
            hull.pop()
        hull.append(i)
    return hull


def curves(support):
    """Hull vertices per level, and the support points marked with front, hull and marginal rate.

    Per level a dict with budgets, acc, energy (per vertex, in ascending order of energy) and rates
    (accuracy per kWh between vertex j and j+1, strictly decreasing).
    """
    result = {}
    tables = []
    for level, sub in support.groupby("level", sort=True):
        sub = sub.sort_values("budget").reset_index(drop=True)
        energy = sub["energy_kwh"].to_numpy(float)
        acc = sub["acc"].to_numpy(float)
        front = pareto_front(energy, acc)
        hull = [front[i] for i in upper_hull(energy[front], acc[front])]
        rates = np.diff(acc[hull]) / np.diff(energy[hull])
        result[int(level)] = {"budgets": sub["budget"].to_numpy(int)[hull], "acc": acc[hull],
                              "energy": energy[hull], "rates": rates}
        sub["on_front"] = sub.index.isin(front)
        sub["on_hull"] = sub.index.isin(hull)
        sub["rate_to_next"] = np.nan
        sub.loc[hull[:-1], "rate_to_next"] = rates
        tables.append(sub)
    return result, pd.concat(tables, ignore_index=True)
