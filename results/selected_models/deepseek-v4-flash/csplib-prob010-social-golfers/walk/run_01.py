import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Builds the social golfers model with sound symmetry breaking and global cardinality constraints.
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

    # ---- Symmetry breaking (sound) ----
    # Fix week 0: first group_size golfers to group 0, next to group 1, etc.
    for g in golfers:
        model += assign[g, 0] == g // group_size

    # For all other weeks, fix golfer 0 to group 0
    for w in weeks[1:]:
        model += assign[0, w] == 0

    # ---- Global cardinality: each group has exactly group_size players per week ----
    for w in weeks:
        model += cp.GlobalCardinalityCount(assign[:, w], groups, np.full(n_groups, group_size))

    # ---- Pairwise meeting at most once ----
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor