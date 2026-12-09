import cpmpy as cp
import numpy as np

def build_model(data):
    at_most   = data["at_most"]
    per_slots = data["per_slots"]
    demand    = data["demand"]
    requires  = np.array(data["requires"], dtype=int)   # shape (n_types, n_options)

    n_types = len(demand)
    n_cars  = sum(demand)
    n_opts  = len(at_most)

    # Decision variable: assign[t, s] = 1 iff car at position s is of type t
    assign = cp.boolvar(shape=(n_types, n_cars), name="assign")

    model = cp.Model()

    # Each position gets exactly one car type
    model += [cp.sum(assign[:, s]) == 1 for s in range(n_cars)]

    # Each car type appears exactly its demand
    model += [cp.sum(assign[t, :]) == demand[t] for t in range(n_types)]

    # Capacity constraints for each option
    for o in range(n_opts):
        L = per_slots[o]
        if L <= 0 or L > n_cars:
            continue
        # Which types require this option?
        req_types = [t for t in range(n_types) if requires[t, o] == 1]
        if not req_types:
            continue
        # Sliding window constraint as a sum over the submatrix
        for s in range(n_cars - L + 1):
            model += cp.sum(assign[req_types, s:(s+L)]) <= at_most[o]

    def extractor():
        assign_val = assign.value()                     # shape (n_types, n_cars)
        seq = np.argmax(assign_val, axis=0).tolist()
        return {"sequence": seq}

    return model, extractor