import numpy as np
import cpmpy as cp


def build_model(data):
    """
    Social golfers model: integer assignment viewpoint, one-directional Boolean
    same-group literals for pairwise at-most-once across weeks, per-week group
    sizes, and a canonical week-0 partition (valid because golfers are
    fully interchangeable).
    Input: n_weeks, n_groups, group_size.
    Output: assign[i][j] = group of golfer i in week j (0-based).
    """
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers = np.arange(n_golfers)
    weeks = np.arange(n_weeks)
    groups = np.arange(n_groups)

    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")

    model = cp.Model()

    # same[(g1,g2,w)] is forced to 1 whenever g1 and g2 share a group in week w.
    # Only this direction is needed for the at-most-once bound.
    same = {}
    for g1 in golfers:
        for g2 in golfers:
            if g2 <= g1:
                continue
            for w in weeks:
                b = cp.boolvar(name=f"same_{g1}_{g2}_{w}")
                model += (assign[g1, w] == assign[g2, w]).implies(b)
                same[(g1, g2, w)] = b

    # C1: each group has exactly group_size players in each week
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # C2: each pair meets at most once across all weeks
    for g1 in golfers:
        for g2 in golfers:
            if g2 <= g1:
                continue
            model += cp.sum([same[(g1, g2, w)] for w in weeks]) <= 1

    # Symmetry breaking: canonical partition in week 0
    for g in golfers:
        model += assign[g, 0] == (g // group_size)

    def extractor():
        return {
            "assign": assign.value().tolist()
        }

    return model, extractor