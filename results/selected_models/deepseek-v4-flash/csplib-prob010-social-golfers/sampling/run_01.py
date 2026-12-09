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

    # Decision variables: group assignment of each golfer each week
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # ------ Symmetry breaking ------
    # Week 0: golfers appear in contiguous blocks of size group_size
    for g in golfers:
        model += assign[g, 0] == g // group_size

    # Golfer 0 always in group 0 in every week
    for w in weeks:
        model += assign[0, w] == 0

    # ------ Exactly group_size players per group per week ------
    for w in weeks:
        for gr in groups:
            model += cp.Count(assign[:, w], gr) == group_size

    # ------ Each pair of players meets at most once ------
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    # ------ Redundant: exactly n_groups distinct groups used per week ------
    for w in weeks:
        model += cp.NValue(assign[:, w]) == n_groups

    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor