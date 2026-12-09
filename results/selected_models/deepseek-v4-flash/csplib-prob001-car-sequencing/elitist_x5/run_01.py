import cpmpy as cp
import numpy as np

def build_model(data):
    # Unpack data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]  # n_types x n_options

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # One‑hot assignment variables: assign[i,t] = 1 if car at position i is of type t
    assign = cp.boolvar(shape=(n_cars, n_types), name="assign")

    model = cp.Model()

    # Exactly one car type per position
    for i in range(n_cars):
        model += (cp.sum(assign[i, :]) == 1)

    # Demand satisfaction
    for t in range(n_types):
        model += (cp.sum(assign[:, t]) == demand[t])

    # Capacity constraints: for each option, sliding window sums
    for o in range(n_options):
        m = per_slots[o]
        limit = at_most[o]
        # Precompute a constant array: requires_col[t] = requires[t][o]
        requires_col = np.array([requires[t][o] for t in range(n_types)], dtype=int)
        for s in range(n_cars - m + 1):
            # Sum over positions s..s+m-1 and all types: assign[pos,t] * requires[t][o]
            window = assign[s:s+m, :]  # shape (m, n_types)
            model += (cp.sum(window * requires_col) <= limit)

    def extractor():
        # Retrieve sequence from assignment matrix
        vals = assign.value()  # 2D numpy array of bools
        seq = [int(np.argmax(vals[i, :])) for i in range(n_cars)]
        return {"sequence": seq}

    return model, extractor