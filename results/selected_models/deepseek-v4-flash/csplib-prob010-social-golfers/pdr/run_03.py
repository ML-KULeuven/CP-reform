import numpy as np
import cpmpy as cp


def build_model(data):
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = range(n_golfers)
    weeks = range(n_weeks)
    groups = range(n_groups)

    # Decision variables: group assignment per golfer and week
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # C1 (GCC): each week, each group appears exactly group_size times
    for w in weeks:
        model += cp.GlobalCardinalityCount(
            assign[:, w],
            list(groups),
            [group_size] * n_groups
        )

    # C2 (symmetry breaking): week 0 groups are fixed for the first n_groups golfers
    for g in groups:
        model += assign[g, 0] == g

    # C3 (pairwise): any two golfers meet at most once
    for i in golfers:
        for j in golfers:
            if i < j:
                model += cp.sum(assign[i] == assign[j]) <= 1

    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor