import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social golfers problem.
    Same input/output contract as the baseline; reformulated with a one-hot
    Boolean viewpoint, linear group-size sums and week-0 symmetry breaking.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Integer viewpoint (used for output and pair constraints)
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    # One-hot Boolean viewpoint: x[g, w, k] <=> golfer g in group k in week w
    x = cp.boolvar(shape=(n_golfers, n_weeks, n_groups), name="x")

    model = cp.Model()

    # Channeling between one-hot and integer viewpoints
    for g in golfers:
        for w in weeks:
            model += cp.sum(x[g, w, :]) == 1
            model += assign[g, w] == cp.sum([k * x[g, w, k] for k in groups])

    # C1: each group has exactly group_size players each week (linear over Booleans)
    for w in weeks:
        for k in groups:
            model += cp.sum(x[:, w, k]) == group_size

    # C2: each pair of golfers shares a group at most once over all weeks
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    # Symmetry breaking: relabel groups so week 0 is the canonical partition
    if n_weeks > 0:
        for g in golfers:
            model += assign[g, 0] == (g // group_size)

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor