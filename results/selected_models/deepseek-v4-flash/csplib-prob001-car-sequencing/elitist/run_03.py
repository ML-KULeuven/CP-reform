import cpmpy as cp
import numpy as np

def build_model(data):
    # Unpack data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_types = len(demand)
    n_options = len(at_most)

    # Pre‑compute which types require each option (as list of indices)
    opt_requires = [[] for _ in range(n_options)]
    for t in range(n_types):
        for o in range(n_options):
            if requires[t][o] == 1:
                opt_requires[o].append(t)

    # Decision variables: binary assignment matrix (n_cars x n_types)
    assign = cp.boolvar(shape=(n_cars, n_types), name="assign")

    model = cp.Model()

    # 1. Each position gets exactly one car type
    model += [cp.sum(assign[i, :]) == 1 for i in range(n_cars)]

    # 2. Demand satisfaction for each type
    model += [cp.sum(assign[:, t]) == demand[t] for t in range(n_types)]

    # 3. Capacity constraints for each option
    for o in range(n_options):
        # Indicator for each car: sum over types that require this option
        car_indicators = [cp.sum(assign[i, opt_requires[o]]) for i in range(n_cars)]
        # Sliding window sums
        w = per_slots[o]
        for s in range(n_cars - w + 1):
            model += cp.sum(car_indicators[s:s + w]) <= at_most[o]

    def extractor():
        vals = assign.value()
        # Extract the type with value 1 for each row
        sequence = [int(np.argmax(vals[i])) for i in range(n_cars)]
        return {"sequence": sequence}

    return model, extractor