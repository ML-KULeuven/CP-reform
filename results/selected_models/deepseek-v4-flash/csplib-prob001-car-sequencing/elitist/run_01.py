import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Car sequencing model using Boolean position-type assignment variables.
    """
    # Unpack data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    # Derived constants
    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Precompute list of types that require each option (for efficiency)
    req_types = [[t for t in range(n_types) if requires[t][o]] for o in range(n_options)]

    # Decision variables: pos[t, i] = 1 if position i is assigned to type t
    pos = cp.boolvar(shape=(n_types, n_cars), name="pos")

    # Model
    model = cp.Model()

    # (1) Exactly one type per position
    for i in range(n_cars):
        model += cp.sum(pos[:, i]) == 1

    # (2) Demand per type
    for t in range(n_types):
        model += cp.sum(pos[t, :]) == demand[t]

    # (3) Sliding window capacity constraints per option
    for o in range(n_options):
        per = per_slots[o]
        if per > n_cars:
            continue
        atmost = at_most[o]
        # List of types that require this option
        rtypes = req_types[o]
        if not rtypes:  # no car needs this option, capacity always satisfied
            continue
        # For each window start
        for s in range(n_cars - per + 1):
            # Sum over window of pos[t,i] for all t that require option o
            window_usage = cp.sum([
                pos[t, i]
                for t in rtypes
                for i in range(s, s + per)
            ])
            model += (window_usage <= atmost)

    # Extractor: return the sequence of types per position
    def extractor():
        # pos.value() is a (n_types x n_cars) numpy boolean array
        val = pos.value()
        # For each position, find the type index with value True
        seq = [int(np.argmax(val[:, i])) for i in range(n_cars)]
        return {"sequence": seq}

    return model, extractor