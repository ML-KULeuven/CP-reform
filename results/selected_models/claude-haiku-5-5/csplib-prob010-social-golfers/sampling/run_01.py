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

    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    # One-hot indicators linked to assign
    x = cp.boolvar(shape=(n_golfers, n_weeks, n_groups), name="x")

    model = cp.Model()

    for i in golfers:
        for w in weeks:
            model += cp.sum(x[i, w, :]) == 1
            model += assign[i, w] == cp.sum([g * x[i, w, g] for g in groups])

    # C1: each group has exactly group_size players each week
    for w in weeks:
        for g in groups:
            model += cp.sum(x[:, w, g]) == group_size

    # C2: pairwise meeting at most once, via boolean equality indicators
    same = {}
    for g1, g2 in all_pairs(golfers):
        bs = []
        for w in weeks:
            b = cp.boolvar(name=f"same_{g1}_{g2}_{w}")
            model += (b == (assign[g1, w] == assign[g2, w]))
            bs.append(b)
        model += cp.sum(bs) <= 1

    # Symmetry breaking: week 0 groups are canonical blocks of golfers
    for i in golfers:
        model += assign[i, 0] == (i // group_size)

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor