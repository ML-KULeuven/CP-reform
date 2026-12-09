import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social golfers model: integer viewpoint with global constraints
    and week-0 block structure. Same input/output contract as the baseline.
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

    # Week 0 partition is fixed up to group relabelling (valid symmetry breaking)
    for i in golfers:
        model += assign[i, 0] == i // group_size

    # C1: each group has exactly group_size players each week (one GCC per week)
    occ = [group_size] * n_groups
    for w in weeks:
        model += cp.GlobalCardinalityCount(list(assign[:, w]), list(groups), occ)

    # C2: each pair of players meets at most once
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    # Redundant: golfers sharing a week-0 group must be separated in every later week
    for b in groups:
        block = [b * group_size + k for k in range(group_size)]
        for w in weeks:
            if w == 0:
                continue
            model += cp.AllDifferent([assign[i, w] for i in block])

    # Symmetry breaking: golfer 0 is in group 0 every week (per-week relabelling)
    for w in weeks:
        model += assign[0, w] == 0

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor