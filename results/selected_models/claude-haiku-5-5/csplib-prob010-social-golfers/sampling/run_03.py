import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    # One-hot Boolean view: x[g, w, k] <=> assign[g, w] == k
    x = cp.boolvar(shape=(n_golfers, n_weeks, n_groups), name="x")

    model = cp.Model()

    # Channel the one-hot view with the integer assignment
    for g in golfers:
        for w in weeks:
            model += cp.sum(x[g, w, :]) == 1
            for k in groups:
                model += (x[g, w, k] == (assign[g, w] == k))

    # C1: each group has exactly group_size players in each week (Boolean sums)
    for w in weeks:
        for k in groups:
            model += cp.sum(x[:, w, k]) == group_size

    # Symmetry breaking: week 0 is canonical (group labels and golfer identities are interchangeable)
    for g in golfers:
        model += assign[g, 0] == (g // group_size)

    # C2: each pair of golfers shares a group in at most one week
    for g1, g2 in all_pairs(golfers):
        same = [(assign[g1, w] == assign[g2, w]) for w in weeks]
        model += cp.sum(same) <= 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor