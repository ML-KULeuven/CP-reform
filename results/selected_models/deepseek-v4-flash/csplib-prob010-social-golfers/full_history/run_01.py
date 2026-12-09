import numpy as np
import cpmpy as cp

def build_model(data):
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    weeks = range(n_weeks)
    golfers = range(n_golfers)
    groups = list(range(n_groups))

    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # C1: each group per week has exactly group_size golfers (global cardinality)
    for w in weeks:
        model += cp.GlobalCardinalityCount(assign[:, w], groups, [group_size] * n_groups)

    # C2: every pair of golfers meets in at most one week
    for g1 in range(n_golfers):
        for g2 in range(g1 + 1, n_golfers):
            model += cp.sum(assign[g1] == assign[g2]) <= 1

    # Symmetry break: fix first golfer's group to 0 in every week
    for w in weeks:
        model += assign[0, w] == 0

    # Symmetry break: fix first week's assignment to canonical labeling
    for g in golfers:
        model += assign[g, 0] == g // group_size

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor