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

    # Each group has exactly group_size players in each week.
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    if n_weeks > 0:
        # Use golfer and group-label symmetry to canonicalize the first week.
        for golfer in range(n_golfers):
            model += assign[golfer, 0] == golfer // group_size

        # Week 0 is fixed by the symmetry break, so constrain only later weeks.
        for g1, g2 in all_pairs(golfers):
            if g1 // group_size == g2 // group_size:
                model += cp.sum(assign[g1, 1:] == assign[g2, 1:]) == 0
            else:
                model += cp.sum(assign[g1, 1:] == assign[g2, 1:]) <= 1

    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor