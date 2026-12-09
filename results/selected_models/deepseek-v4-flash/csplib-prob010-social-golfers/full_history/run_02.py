import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    --- Problem description ---
    The coordinator of a local golf club has come to you with the following problem. In their club, there are social
golfers, each of whom play golf once a week, and always in groups. They would like you to come up with a schedule
of play for these golfers, such that no golfer plays in the same group as any other golfer on more than one occasion.

    --- JSON solution format ---
    key: "assign"
    value: A list of lists where assign[i][j] is the group number of golfer i in week j (0-based).
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "n_weeks": int,     // Number of weeks
        "n_groups": int,    // Number of groups per week
        "group_size": int   // Size of each group
    }

    -----------------------------------------
    Builds the social golfers model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Decision variable: group of each golfer each week
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # Symmetry breaking: fix the first week to consecutive groups
    for g in golfers:
        model += (assign[g, 0] == g // group_size)

    # C1: Each group has exactly group_size players each week
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # C2: Each pair of players meets at most once
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor