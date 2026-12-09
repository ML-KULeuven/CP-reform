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

    # Decision variables: assign[golfer, week] = group number
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # --- Symmetry breaking: fix first week to a canonical pattern ---
    # Golfer i goes to group i // group_size in week 0.
    # This eliminates group permutations in the first week.
    model += (assign[:, 0] == np.arange(n_golfers) // group_size)

    # C1: Each group has exactly group_size players every week
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # C2: Every pair of golfers meets at most once
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor