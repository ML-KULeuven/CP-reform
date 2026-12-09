import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social golfers model with:
      - baseline C1 (group sizes per week) and C2 (pairs meet at most once),
      - canonical week 0 (golfer i in block i // group_size), which is a valid
        symmetry break under golfer and group-label permutations,
      - redundant AllDifferent over each week-0 block in every week (golfers
        sharing a group in week 0 must be separated in all other weeks).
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

    # C1: each group has exactly group_size players in every week
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # C2: each pair of players meets at most once
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    # Symmetry breaking: canonical week 0 (blocks of consecutive golfers)
    if n_weeks > 0:
        for i in golfers:
            model += assign[i, 0] == int(i // group_size)

    # Redundant: golfers sharing a week-0 group are pairwise separated in all weeks
    for k in groups:
        block = [int(i) for i in range(k * group_size, (k + 1) * group_size)]
        for w in weeks:
            if w == 0:
                continue
            model += cp.AllDifferent([assign[i, w] for i in block])

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor