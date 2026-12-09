import cpmpy as cp
import numpy as np

def build_model(data):
    # Unpack data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]  # list of lists (n_types x n_options), original types

    # Original counts
    n_cars = sum(demand)
    n_options = len(at_most)
    n_types_orig = len(demand)

    # Preprocess: keep only types with positive demand
    active_types = [t for t in range(n_types_orig) if demand[t] > 0]
    m = len(active_types)                          # number of active types

    # Build mapping from new index (0..m-1) to original type number
    orig_type_of = {new: old for new, old in enumerate(active_types)}

    # Reduced demand and requires for active types only
    demand_active = [demand[t] for t in active_types]
    requires_active = [requires[t] for t in active_types]  # list of lists (m x n_options)

    # Convert to numpy for fast operations
    requires_np = np.array(requires_active, dtype=int)

    # Precompute, for each option, the set of active types that require it
    req_types = [
        [new_t for new_t in range(m) if requires_np[new_t, o] == 1]
        for o in range(n_options)
    ]

    # Decision variables: only for active types
    x = cp.boolvar(shape=(n_cars, m), name="x")

    model = cp.Model()

    # Exactly one type per position (over active types)
    for p in range(n_cars):
        model += (cp.sum(x[p, :]) == 1)

    # Demand satisfaction (over active types)
    for new_t in range(m):
        model += (cp.sum(x[:, new_t]) == demand_active[new_t])

    # Capacity constraints: per‑window sums over types requiring each option
    for o in range(n_options):
        L = per_slots[o]
        cap = at_most[o]
        types_for_o = req_types[o]
        for s in range(n_cars - L + 1):
            window_sum = cp.sum([
                x[p, new_t]
                for p in range(s, s + L)
                for new_t in types_for_o
            ])
            model += (window_sum <= cap)

    def extractor():
        values = x.value()
        seq = []
        for p in range(n_cars):
            # Find the active type with value 1
            for new_t in range(m):
                if values[p, new_t]:
                    seq.append(orig_type_of[new_t])
                    break
        return {"sequence": seq}

    return model, extractor