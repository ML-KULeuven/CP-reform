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

    # Decision variables: assign[golfer, week] -> group
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    # Auxiliary Boolean variables: meet[g1,g2,week] indicates they meet in that week
    # Only for g1 < g2 (all_pairs gives unique unordered pairs)
    pair_indices = list(all_pairs(golfers))
    meet = cp.boolvar(shape=(len(pair_indices), n_weeks), name="meet")

    model = cp.Model()

    # Cardinality: each group has exactly group_size players each week
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # Symmetry breaking: fix golfer 0 to group 0 in week 0
    model += assign[0, 0] == 0

    # Pair constraints with channeling
    for idx, (g1, g2) in enumerate(pair_indices):
        for w in weeks:
            # meet[idx,w] == (assign[g1,w] == assign[g2,w])
            model += (meet[idx, w]).implies(assign[g1, w] == assign[g2, w])
            model += (~meet[idx, w]).implies(assign[g1, w] != assign[g2, w])
        # at most one meeting over all weeks
        model += cp.sum(meet[idx, :]) <= 1

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor