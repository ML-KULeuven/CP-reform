import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social Golfers with a stronger symmetry break on week 0:
    - Golfer 0 is always in group 0.
    - If group_size >= 2, Golfer 1 is also in group 0.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Decision variables: assign[golfer, week] = group number
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # ---- Symmetry break on week 0 ----
    model += assign[0, 0] == 0
    if group_size >= 2:
        model += assign[1, 0] == 0

    # ---- Group sizes: exactly group_size players in each group every week ----
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # ---- Every pair of golfers meets at most once ----
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor