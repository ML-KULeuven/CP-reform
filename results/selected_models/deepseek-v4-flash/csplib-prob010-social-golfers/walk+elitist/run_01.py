import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social golfers: GlobalCardinalityCount + light symmetry break (golfer0->group0 in week0).
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")
    model = cp.Model()

    # Light symmetry break: golfer 0 in group 0 in week 0
    model += (assign[0, 0] == 0)

    # C1: Each group has exactly group_size players per week
    for w in weeks:
        model += cp.GlobalCardinalityCount(assign[:, w], groups, [group_size] * n_groups)

    # C2: Each pair of players meets at most once
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor