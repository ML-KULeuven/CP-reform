import cpmpy as cp
import numpy as np

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = np.array(data["requires"])  # (n_types, n_options)

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Decision variables: x[p, t] == 1 iff car at position p is type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    model = cp.Model()

    # Exactly one type per position
    for p in range(n_cars):
        model += cp.sum(x[p, :]) == 1

    # Demand satisfaction
    for t in range(n_types):
        model += cp.sum(x[:, t]) == demand[t]

    # Capacity constraints: sum_{p in window} (requires[t][o] * x[p,t]) <= at_most[o]
    for o in range(n_options):
        limit = at_most[o]
        window_len = per_slots[o]
        for s in range(n_cars - window_len + 1):
            # Build linear sum over the window
            expr = 0
            for p in range(s, s + window_len):
                for t in range(n_types):
                    if requires[t, o] == 1:
                        expr += x[p, t]
            model += expr <= limit

    def extractor():
        # Recover sequence: for each position, find the type with x true
        x_val = x.value()
        seq = [int(np.flatnonzero(x_val[p, :])[0]) for p in range(n_cars)]
        return {"sequence": seq}

    return model, extractor