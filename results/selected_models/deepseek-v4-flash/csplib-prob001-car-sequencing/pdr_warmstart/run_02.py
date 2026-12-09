import cpmpy as cp
import numpy as np

def build_model(data):
    # Unpack input data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    # Derived sizes
    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Precompute, for each option, the set of car types that require that option
    req_types = []
    for o in range(n_options):
        req_types.append([t for t in range(n_types) if requires[t][o] == 1])

    # Decision variables: assign[car,type] == 1 iff car is of type t
    assign = cp.boolvar(shape=(n_cars, n_types), name="assign")

    model = cp.Model()

    # Each car must be assigned exactly one type
    for i in range(n_cars):
        model += cp.sum(assign[i, :]) == 1

    # Demand satisfaction: exactly demand[t] cars of each type t
    for t in range(n_types):
        model += cp.sum(assign[:, t]) == demand[t]

    # Capacity constraints for each option
    for o in range(n_options):
        window_size = per_slots[o]
        max_allowed = at_most[o]
        # For each contiguous window of size window_size
        for start in range(n_cars - window_size + 1):
            # Sum of assign for types requiring option o in the window
            window_vars = [assign[i, t] for i in range(start, start + window_size)
                           for t in req_types[o]]
            model += cp.sum(window_vars) <= max_allowed

    def extractor():
        # Build the car sequence from the assign matrix
        seq = []
        for i in range(n_cars):
            row = assign[i].value()          # numpy array of 0/1
            car_type = int(np.argmax(row))   # index of the single 1
            seq.append(car_type)
        return {"sequence": seq}

    return model, extractor