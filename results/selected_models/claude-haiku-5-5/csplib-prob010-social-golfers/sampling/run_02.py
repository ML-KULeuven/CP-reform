import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social golfers model.
    Viewpoint: integer assign[g,w] plus Boolean channel x[g,w,k] <=> (assign[g,w] == k).
    Symmetry breaking: week 0 is canonical (golfer i in group i // group_size).
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")
    x = cp.boolvar(shape=(n_golfers, n_weeks, n_groups), name="x")

    model = cp.Model()

    # Channel integer and Boolean viewpoints
    for g in golfers:
        for w in weeks:
            model += cp.sum(x[g, w, :]) == 1
            model += assign[g, w] == cp.sum([k * x[g, w, k] for k in groups])

    # C1: each group has exactly group_size players in each week (linear on Booleans)
    for w in weeks:
        for k in groups:
            model += cp.sum(x[:, w, k]) == group_size

    # C2: each pair of golfers shares a group at most once over all weeks
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    # Symmetry breaking: canonical first week (valid by relabelling groups and golfers)
    if n_weeks > 0:
        for g in golfers:
            model += assign[g, 0] == (g // group_size)

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor