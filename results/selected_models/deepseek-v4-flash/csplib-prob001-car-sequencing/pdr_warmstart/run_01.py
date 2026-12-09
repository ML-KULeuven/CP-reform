import cpmpy as cp
import numpy as np

def build_model(data):
    # 1. Unpack parameters
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    # 2. Derived constants
    n_cars = sum(demand)
    n_types = len(demand)
    n_options = len(at_most)

    # Precompute for each option the list of types that require it
    req_types = [
        [t for t in range(n_types) if requires[t][o] == 1]
        for o in range(n_options)
    ]

    # 3. Decision variables
    # pos[t][i] == 1 iff car at position i is of type t
    pos = cp.boolvar(shape=(n_types, n_cars), name="pos")

    # 4. Model
    model = cp.Model()

    # Exactly one type per position
    for i in range(n_cars):
        model += cp.sum(pos[:, i]) == 1

    # Demand satisfaction
    for t in range(n_types):
        model += cp.sum(pos[t, :]) == demand[t]

    # Capacity constraints: at most X cars requiring option o in any Y consecutive cars
    for o in range(n_options):
        Y = per_slots[o]
        X = at_most[o]
        types_o = req_types[o]
        for s in range(n_cars - Y + 1):
            # sum_{i=s..s+Y-1} sum_{t in types_o} pos[t][i] <= X
            window_sum = cp.sum([
                pos[t][i] for t in types_o for i in range(s, s + Y)
            ])
            model += window_sum <= X

    # 5. Extractor: reconstruct the sequence from pos values
    def extractor():
        seq = []
        for i in range(n_cars):
            # exactly one type is true per column
            car_type = [t for t in range(n_types) if pos[t][i].value()][0]
            seq.append(car_type)
        return {"sequence": seq}

    return model, extractor