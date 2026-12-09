import cpmpy as cp
import numpy as np

def build_model(data):
    # Unpack data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    # Derived sizes
    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Decision variables: x[s,t] = 1 if car at position s is of type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    model = cp.Model()

    # Exactly one type per position
    for s in range(n_cars):
        model += (cp.sum(x[s, :]) == 1)

    # Demand per type
    for t in range(n_types):
        model += (cp.sum(x[:, t]) == demand[t])

    # Capacity constraints per option
    for o in range(n_options):
        # pre‑compute the requirement for each type for this option
        req = np.array([requires[t][o] for t in range(n_types)], dtype=int)
        window_size = per_slots[o]
        max_allowed = at_most[o]
        for s in range(n_cars - window_size + 1):
            # weighted sum over the window: sum_{i=0}^{window_size-1} sum_t requires[t][o] * x[s+i,t]
            model += (cp.sum(x[s:s+window_size, :] * req) <= max_allowed)

    def extractor():
        x_val = x.value()
        seq = [int(np.flatnonzero(x_val[s])[0]) for s in range(n_cars)]
        return {"sequence": seq}

    return model, extractor