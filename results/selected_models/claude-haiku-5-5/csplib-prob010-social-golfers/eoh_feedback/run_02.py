import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social golfers model.
    One-hot Boolean membership x[g,w,k] channeled with the integer assignment
    view, GlobalCardinalityCount on each week's assignment column for group
    sizes, the baseline pair constraint, and a week-0 value-symmetry break.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")
    x = cp.boolvar(shape=(n_golfers, n_weeks, n_groups), name="x")

    model = cp.Model()

    # Channeling between one-hot Booleans and the integer view
    for g in golfers:
        for w in weeks:
            model += cp.sum(x[g, w, :]) == 1
            model += assign[g, w] == cp.sum([int(k) * x[g, w, k] for k in groups])

    # C1: each group has exactly group_size players in each week,
    # expressed as a global cardinality constraint on the integer column
    occ = [int(group_size)] * int(n_groups)
    for w in weeks:
        model += cp.GlobalCardinalityCount(assign[:, w], [int(k) for k in groups], occ)

    # C2: each pair meets at most once across all weeks (baseline form)
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1, :] == assign[g2, :]) <= 1

    # Symmetry breaking: fix week 0 to contiguous blocks of golfers
    for g in golfers:
        model += x[g, 0, g // group_size] == 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor