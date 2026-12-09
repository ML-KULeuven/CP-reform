import cpmpy as cp
import numpy as np


def build_model(data):
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    assign = cp.intvar(
        0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign"
    )

    model = cp.Model()

    # Each group has exactly group_size golfers in each week.
    for gr in range(n_groups):
        for w in range(n_weeks):
            model += cp.sum(assign[:, w] == gr) == group_size

    # No pair of golfers meets in more than one week.
    for g1 in range(n_golfers):
        for g2 in range(g1 + 1, n_golfers):
            model += cp.sum(assign[g1] == assign[g2]) <= 1

    # Break golfer and group label symmetry in the first week.
    if n_weeks > 0:
        for golfer in range(n_golfers):
            model += assign[golfer, 0] == golfer // group_size

    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor