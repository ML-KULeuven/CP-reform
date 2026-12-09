import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Car sequencing model with symmetry breaking:
    types with identical option requirements are merged into supertypes.
    """
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)

    # Group types with identical requirement rows
    row_to_types = {}
    for t, row in enumerate(requires):
        key = tuple(row)
        row_to_types.setdefault(key, []).append(t)

    groups = list(row_to_types.values())                # list of lists of original type indices
    n_groups = len(groups)
    group_demand = [sum(demand[t] for t in grp) for grp in groups]
    # requirement row for each group (same for all members)
    group_requires = [requires[grp[0]] for grp in groups]

    # Decision variable: X[p,g] = 1 if position p is assigned group g
    X = cp.boolvar(shape=(n_cars, n_groups), name="X")
    model = cp.Model()

    # Each position gets exactly one group
    model += [cp.sum(X[p, :]) == 1 for p in range(n_cars)]

    # Demand per group
    model += [cp.sum(X[:, g]) == group_demand[g] for g in range(n_groups)]

    # Capacity constraints (direct linear form, no auxiliary variables)
    for opt in range(n_options):
        ps = per_slots[opt]
        for start in range(n_cars - ps + 1):
            window_sum = cp.sum(
                cp.sum(group_requires[g][opt] * X[p, g] for g in range(n_groups))
                for p in range(start, start + ps)
            )
            model += window_sum <= at_most[opt]

    def extractor():
        X_val = X.value()
        # For each group, prepare a list of original type IDs in the order they appear
        # We will assign types in increasing position order.
        # First, collect positions per group
        pos_per_group = [[] for _ in range(n_groups)]
        for p in range(n_cars):
            for g in range(n_groups):
                if X_val[p, g] == 1:
                    pos_per_group[g].append(p)
                    break

        # Build the full sequence
        seq = [0] * n_cars
        for g, positions in enumerate(pos_per_group):
            # positions are already sorted because we iterated p from 0..n_cars-1
            types = groups[g]   # list of original type indices
            offset = 0
            for t in types:
                count = demand[t]
                for _ in range(count):
                    p = positions[offset]
                    seq[p] = t
                    offset += 1
        return {"sequence": seq}

    return model, extractor