import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social golfers model with global cardinality for group sizes.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Decision variables: assign[golfer, week] -> group number (0..n_groups-1)
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # C1: Each week, each group appears exactly group_size times (global cardinality)
    for w in weeks:
        model += cp.GlobalCardinalityCount(assign[:, w], groups, [group_size] * n_groups)

    # C2: Each pair of players meets at most once
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    # ----- Symmetry breaking (same as parent) -----
    # Week 0: assign first n_groups golfers to distinct groups (0 .. n_groups-1)
    for i in range(n_groups):
        model += assign[i, 0] == i

    # Every week: golfer 0 always in group 0 (removes group label symmetry)
    for w in weeks:
        model += assign[0, w] == 0

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor