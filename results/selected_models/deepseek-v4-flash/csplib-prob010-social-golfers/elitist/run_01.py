import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    --- Problem description ---
    Social Golfers problem: schedule golfers into groups each week so that no pair
    of golfers meets in the same group more than once.

    --- Input data (JSON) ---
    {
        "n_weeks": int,     // Number of weeks
        "n_groups": int,    // Number of groups per week
        "group_size": int   // Size of each group
    }

    --- Output extractor ---
    returns dict with key "assign":
        assign[i][j] = group of golfer i in week j (0-based int)
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Decision variable: assign[golfer, week]
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # ---- Symmetry breaking: fix the first week ----
    for i in range(n_golfers):
        model += assign[i, 0] == i // group_size

    # ---- Symmetry breaking: fix golfer 0 to group 0 in all weeks ----
    model += assign[0, :] == 0

    # ---- Group size constraints for weeks 1…W-1 using global cardinality ----
    for w in weeks[1:]:
        model += cp.GlobalCardinalityCount(
            assign[:, w],          # variable array
            groups,                # values to count
            [group_size] * n_groups  # required occurrences per value
        )

    # ---- Pairwise: each pair of golfers meets at most once ----
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor