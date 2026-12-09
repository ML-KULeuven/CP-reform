import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Builds the social golfers model with symmetry breaking in week 0.
    Input data includes n_weeks, n_groups, group_size.
    Returns (model, extractor) where extractor returns { "assign": list of lists }.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Decision variables: assign[golfer, week] = group number (0..n_groups-1)
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # ---------- Symmetry breaking: fix week 0 to a canonical partition ----------
    # Golfer g goes to group floor(g / group_size)
    for g in golfers:
        model += assign[g, 0] == g // group_size

    # ---------- C1: each group in each week has exactly group_size players ----------
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # ---------- C2: each pair of golfers meets at most once across all weeks ----------
    for g1, g2 in all_pairs(golfers):
        # sum over weeks of indicator that they are in the same group <= 1
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    # ---------- Extractor ----------
    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor