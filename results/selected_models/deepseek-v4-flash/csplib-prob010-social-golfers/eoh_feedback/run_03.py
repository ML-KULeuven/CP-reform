import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social Golfers Problem with explicit meet variables.
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    # Decision variables: assign[golfer, week] ∈ {0..n_groups-1}
    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    # Auxiliary meet variables: meet[week, g1, g2] (full matrix, all pairs)
    meet = cp.boolvar(shape=(n_weeks, n_golfers, n_golfers), name="meet")

    model = cp.Model()

    # ----- Original constraints -----
    # C1: Each group in each week has exactly group_size players
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # C2 (reformulated via meet): each pair meets at most once
    for g1, g2 in all_pairs(golfers):
        model += cp.sum(meet[weeks, g1, g2]) <= 1

    # ----- Channeling constraints -----
    # meet[w, g1, g2] <=> (assign[g1, w] == assign[g2, w])
    for w in weeks:
        for g1, g2 in all_pairs(golfers):
            model += (assign[g1, w] == assign[g2, w]) == meet[w, g1, g2]

        # Symmetry and diagonal of meet (optional but helps consistency)
        for i in golfers:
            model += ~meet[w, i, i]  # a golfer always meets themselves? false
        # Symmetry: meet[w, i, j] == meet[w, j, i]  (not needed if we only use i<j,
        # but added for completeness)
        for i in golfers:
            for j in golfers:
                if i < j:
                    model += meet[w, i, j] == meet[w, j, i]

    # ----- Symmetry breaking (light) -----
    # Fix week 0 to canonical groups (players in consecutive order)
    for i in golfers:
        model += assign[i, 0] == i // group_size

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor