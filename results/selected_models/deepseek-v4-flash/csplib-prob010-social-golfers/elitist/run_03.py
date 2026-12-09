import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Build a Social Golfers model with strong first-week symmetry breaking.

    Input data keys:
        "n_weeks": int,
        "n_groups": int,
        "group_size": int

    Returns:
        model: cp.Model with constraints
        extractor: function -> {"assign": list of lists (n_golfers x n_weeks)}
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Decision variable: assign[golfer, week] -> group (0..n_groups-1)
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # ----- Strong symmetry breaking: fix first week to canonical partition -----
    # Golfer i goes to group floor(i / group_size)
    first_week_assign = (golfers // group_size).astype(int)   # canonical group for each golfer
    model += assign[:, 0] == first_week_assign

    # ----- Group size constraints -----
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # ----- Pairwise meeting at most once -----
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor