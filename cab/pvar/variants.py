"""Variants for research question B: the method of the policy generator with fewer inputs.

The variants are built with the functions of the generator (polgen); only the inputs change.
If a variant does not see the level, every level gets the same shared measured curve: per budget the
weighted mean over levels of accuracy and energy. If it does not see the CI, there is a single
bucket with the annual mean of the CI. The full system is built as well, so that it can be checked that
building here gives the same policies as the generator.
"""
import numpy as np

from cab.polgen import frontier, policy

# name, sees level, sees CI
VARIANTS = [("full system", True, True), ("difficulty-only", True, False),
            ("carbon-only", False, True), ("fixed budget", False, False)]


def build(support, weights, ci, shares):
    """All four variants from the support points of the generator (training questions); ci and shares of the buckets as there."""
    own, _ = frontier.curves(support)
    shared, _ = frontier.curves(pooled(support, weights))
    common = {d: shared[0] for d in own}
    out = {}
    for name, sees_level, sees_ci in VARIANTS:
        curves = own if sees_level else common
        c, s = ci, shares
        if not sees_ci:
            c, s = np.array([shares @ ci]), np.array([1.0])
        regions = policy.lambda_path(curves, c)
        out[name] = {"sees_ci": sees_ci, "path": policy.path_values(regions, curves, c, s, weights),
                     "tables": policy.all_tables(regions, curves)}
    return out


def pooled(support, weights):
    """The shared measured curve as support points of a single level 0."""
    w = support["level"].map(weights)
    s = support.assign(acc=support["acc"] * w, energy_kwh=support["energy_kwh"] * w)
    s = s.groupby("budget", as_index=False)[["acc", "energy_kwh"]].sum()
    return s.assign(level=0)


def one_bucket(year):
    """The same year with only one bucket: all hours, CI weight = annual mean."""
    return {"shares": np.array([1.0]), "ci_weight": np.array([year["ci_weight"].sum()])}


def read_off(path, reference, taus):
    """The most accurate point and, per τ, the cheapest policy with training accuracy ≥ reference − τ.

    reference is the highest training accuracy of the full system. If the variant does not reach the
    threshold, region is None.
    """
    acc = path["acc"].to_numpy()
    points = [{"punkt": "peak", "tau": None, "region": 0}]
    for tau in taus:
        ok = np.flatnonzero(acc >= reference - tau / 100 - 1e-12)
        region = int(ok[-1]) if len(ok) else None
        points.append({"punkt": f"τ={tau:g}", "tau": tau, "region": region})
    return points
