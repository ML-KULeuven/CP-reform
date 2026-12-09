import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Builds the social golfers model with symmetry breaking on the first week.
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

    # Symmetry breaking: fix first week to a contiguous block assignment
    for i in golfers:
        model += assign[i, 0] == i // group_size

    # C1: Each group has exactly group_size players in every week
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # C2: Each pair of golfers meets at most once
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor