import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social golfers: schedule n_weeks rounds of n_groups groups of size group_size,
    such that no two golfers share a group more than once.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # One-hot Boolean encoding: x[g, w, k] = golfer g in group k during week w
    x = cp.boolvar(shape=(n_golfers, n_weeks, n_groups), name="x")

    # Integer view used for the output
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # Channelling: each golfer-week has exactly one group, and assign is its index
    for g in golfers:
        for w in weeks:
            model += cp.sum(x[g, w, :]) == 1
            model += assign[g, w] == cp.sum([k * x[g, w, k] for k in groups])

    # C1: each group in each week has exactly group_size players (linear over Booleans)
    for w in weeks:
        for k in groups:
            model += cp.sum(x[:, w, k]) == group_size

    # C2: each pair of golfers shares a group in at most one week
    # same[p, w] is the Boolean "a and b are in the same group in week w"
    for a, b in all_pairs(golfers):
        same = [cp.boolvar() for _ in weeks]
        for w in weeks:
            model += same[w] == (assign[a, w] == assign[b, w])
        model += cp.sum(same) <= 1

    # Symmetry breaking (valid by golfer and group-label symmetry):
    # fix week 0 to contiguous blocks of golfers per group
    if n_weeks > 0:
        for g in golfers:
            model += x[g, 0, g // group_size] == 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor