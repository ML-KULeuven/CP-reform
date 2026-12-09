import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Social Golfers: schedule groups over weeks so that any two golfers meet at most once.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # decision variables: assign[golfer, week] = group label (0..n_groups-1)
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # ---- Symmetry breaking ----
    # Fix week 0 to a canonical partition: consecutive blocks of group_size
    canon_week0 = np.repeat(groups, group_size)  # e.g. [0,0,0,1,1,1,...]
    model += (assign[:, 0] == canon_week0)

    # Fix golfer 0 to group 0 in all weeks
    model += (assign[0, :] == 0)

    # ---- C1: each group has exactly group_size golfers each week ----
    for w in weeks:
        model += cp.GlobalCardinalityCount(assign[:, w], groups, [group_size] * n_groups)

    # ---- C2: each pair of golfers meets at most once ----
    for g1, g2 in all_pairs(golfers):
        model += (cp.sum(assign[g1] == assign[g2]) <= 1)

    # ---- Extractor ----
    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor