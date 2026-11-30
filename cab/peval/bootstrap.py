"""95 % intervals for accuracies from a bootstrap over the questions, drawn separately per level."""
import numpy as np

N_BOOT = 2000
SEED = 20261115


def draws(n_by_level):
    """Per level, N_BOOT draws of questions with replacement.
    All quantities of a model use the same draws; differences are therefore paired.
    """
    rng = np.random.default_rng(SEED)
    out = {}
    for d in sorted(n_by_level):
        out[d] = rng.integers(0, n_by_level[d], size=(N_BOOT, n_by_level[d]))
    return out


def interval(values, weights, samples):
    """Weighted mean over levels of the per-question values, with a 95 % percentile interval."""
    point = 0.0
    boot = np.zeros(N_BOOT)
    for d, v in values.items():
        point += weights[d] * v.mean()
        boot += weights[d] * v[samples[d]].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def difference(a, b, weights, samples):
    """Paired difference a − b of the level means, with a 95 % interval."""
    diff = {}
    for d in a:
        diff[d] = a[d] - b[d]
    return interval(diff, weights, samples)
