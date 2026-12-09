import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Social Golfers model with minimal symmetry breaking:
    Only fix the first week to have consecutive groups (renaming golfers).
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]
    n_golfers = n_groups * group_size

    golfers = np.arange(n_golfers)
    weeks   = np.arange(n_weeks)
    groups  = np.arange(n_groups)

    # Decision variables: assign[golfer, week] = group number
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # --- Symmetry breaking: fix first week partition ---
    for g in golfers:
        model += (assign[g, 0] == g // group_size)

    # --- Original constraints ---

    # C1: Each group has exactly group_size players each week
    for gr in groups:
        for w in weeks:
            model += (cp.sum(assign[:, w] == gr) == group_size)

    # C2: Any two golfers meet at most once
    for g1, g2 in all_pairs(golfers):
        model += (cp.sum(assign[g1] == assign[g2]) <= 1)

    # Extractor
    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor