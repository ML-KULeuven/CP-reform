import cpmpy as cp
import numpy as np

def build_model(data):
    # Unpack data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]          # n_types x n_options, 0/1

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Precompute for each option the list of car types that require it
    req_types = [[] for _ in range(n_options)]
    for t in range(n_types):
        for o in range(n_options):
            if requires[t][o] == 1:
                req_types[o].append(t)

    # Assignment variables: assign[t][pos] = 1 iff car type t at position pos
    assign = cp.boolvar(shape=(n_types, n_cars), name="assign")

    model = cp.Model()

    # Exactly one car type per position (column constraint)
    for pos in range(n_cars):
        model += cp.sum(assign[:, pos]) == 1

    # Demand satisfaction (row constraint)
    for t in range(n_types):
        model += cp.sum(assign[t, :]) == demand[t]

    # Capacity constraints: sliding window for each option
    for o in range(n_options):
        k = per_slots[o]                    # window length
        max_in_window = at_most[o]          # max allowed
        types_with_option = req_types[o]
        if not types_with_option:
            continue   # no car requires this option, always satisfied
        for start in range(n_cars - k + 1):
            # Compact sum over the rectangular slice (types x columns)
            window_sum = cp.sum(assign[types_with_option, start:start+k])
            model += window_sum <= max_in_window

    def extractor():
        sol = assign.value()   # 2D numpy array, shape (n_types, n_cars)
        # For each position, find the unique type that is True
        sequence = [int(np.flatnonzero(sol[:, p])[0]) for p in range(n_cars)]
        return {"sequence": sequence}

    return model, extractor