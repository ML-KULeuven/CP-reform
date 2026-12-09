import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Builds the social golfers problem with symmetry breaking on the first week.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Decision variable: assign[golfer, week] = group number (0..n_groups-1)
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # ----- Symmetry breaking: fix week 0 assignment -----
    # Golfers are assigned in consecutive blocks of size group_size.
    for i in golfers:
        model += (assign[i, 0] == i // group_size)

    # ----- Constraint 1: each group has exactly group_size players every week -----
    for g in groups:
        for w in weeks:
            model += (cp.sum(assign[:, w] == g) == group_size)

    # ----- Constraint 2: each pair of players meets at most once -----
    for g1, g2 in all_pairs(golfers):
        model += (cp.sum(assign[g1, :] == assign[g2, :]) <= 1)

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor