"""Expected values per request: policies over the hours of a year, fixed runs without reference to the CI."""
import numpy as np


def level_weights(mode, n_by_level):
    """Weight per level: equal ("level"), by number of questions ("questions") or as a fixed
    mix over the levels 0-6, proportional to "middle": min(d+1, 7-d), "easy": 7-d, "hard": d+1."""
    if mode == "level":
        raw = {d: 1 for d in n_by_level}
    elif mode == "questions":
        raw = dict(n_by_level)
    elif mode == "middle":
        raw = {d: min(d + 1, 7 - d) for d in n_by_level}
    elif mode == "easy":
        raw = {d: 7 - d for d in n_by_level}
    elif mode == "hard":
        raw = {d: d + 1 for d in n_by_level}
    else:
        raise ValueError(f"unbekannte Gewichtung {mode!r}")
    total = sum(raw.values())
    return {d: w / total for d, w in raw.items()}


def level_means(grid, factors=None):
    """Mean over the questions per level and budget; with factors the energy is scaled per budget."""
    means = {}
    for d, mats in grid.items():
        energy = mats["energy"].mean(axis=0)
        if factors is not None:
            energy = energy * factors
        means[d] = {"correct": mats["correct"].mean(axis=0), "energy": energy, "tokens": mats["tokens"].mean(axis=0)}
    return means


def policy_values(matrix, means, weights, year):
    """Accuracy, energy (kWh), CO2 (g) and thinking tokens per request, averaged over all hours of the year.

    matrix: level X bucket with the column index of the budget. Every hour belongs to one bucket;
    so the share of hours and the CI weight per bucket are enough.
    """
    acc = energy = co2 = tokens = 0.0
    for i, d in enumerate(sorted(means)):
        cols = matrix[i]
        acc += weights[d] * float(year["shares"] @ means[d]["correct"][cols])
        energy += weights[d] * float(year["shares"] @ means[d]["energy"][cols])
        co2 += weights[d] * float(year["ci_weight"] @ means[d]["energy"][cols])
        tokens += weights[d] * float(year["shares"] @ means[d]["tokens"][cols])
    return {"acc": acc, "energy_kwh": energy, "co2_g": co2, "think_tokens": tokens}


def policy_correct(matrix, grid, year):
    """Per question, the share of hours in which it is answered correctly under the policy."""
    out = {}
    for i, d in enumerate(sorted(grid)):
        out[d] = grid[d]["correct"][:, matrix[i]] @ year["shares"]
    return out


def column(grid, j):
    """The values per question at one fixed budget (column j)."""
    out = {}
    for d, mats in grid.items():
        out[d] = {name: m[:, j] for name, m in mats.items()}
    return out


def oracle(grid):
    """Per question the smallest budget with a correct answer; without a correct answer the smallest budget."""
    out = {}
    for d, mats in grid.items():
        right = mats["correct"] > 0
        choice = np.where(right.any(axis=1), right.argmax(axis=1), 0)
        rows = np.arange(len(choice))
        out[d] = {name: m[rows, choice] for name, m in mats.items()}
        out[d]["choice"] = choice
    return out


def fixed_values(per_question, weights, ci_mean, energy_factor=None):
    """Expected values of a run without reference to the CI (natural, Oracle, one budget); CO2 with the annual mean."""
    acc = energy = tokens = 0.0
    for d, v in per_question.items():
        e = v["energy"] if energy_factor is None else v["energy"] * energy_factor[d]
        acc += weights[d] * v["correct"].mean()
        energy += weights[d] * e.mean()
        tokens += weights[d] * v["tokens"].mean()
    return {"acc": acc, "energy_kwh": energy, "co2_g": energy * ci_mean, "think_tokens": tokens}
