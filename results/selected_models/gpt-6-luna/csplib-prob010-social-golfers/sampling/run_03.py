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

    assign = cp.intvar(
        0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign"
    )
    model = cp.Model()

    # Each group has exactly group_size golfers in every week.
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # Each pair of golfers meets in at most one week.
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(assign[g1] == assign[g2]) <= 1

    # Break golfer and group-label symmetry in the first week.
    if n_weeks > 0:
        for golfer in range(n_golfers):
            model += assign[golfer, 0] == golfer // group_size

    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor