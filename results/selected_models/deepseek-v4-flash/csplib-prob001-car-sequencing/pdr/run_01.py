import cpmpy as cp
import numpy as np

def build_model(data):
    # Unpack parameters
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    requires = cp.cpm_array(requires)   # for safe indexing

    # Decision variables: boolean assignment matrix (n_cars × n_types)
    assign = cp.boolvar(shape=(n_cars, n_types), name="assign")

    model = cp.Model()

    # Exactly one type per position
    for p in range(n_cars):
        model += cp.sum(assign[p, :]) == 1

    # Demand per type
    for t in range(n_types):
        model += cp.sum(assign[:, t]) == demand[t]

    # Capacity constraints: maximum over sliding windows
    for o in range(n_options):
        L = per_slots[o]
        K = at_most[o]
        req_o = requires[:, o]   # column vector
        # Build list of window sums
        window_sums = [
            cp.sum(assign[s:s+L, :] * req_o)
            for s in range(n_cars - L + 1)
        ]
        # Single max constraint per option
        model += cp.max(window_sums) <= K

    # Extractor: recover sequence as argmax over rows
    def extractor():
        seq = [int(np.argmax(assign[p].value())) for p in range(n_cars)]
        return {"sequence": seq}

    return model, extractor