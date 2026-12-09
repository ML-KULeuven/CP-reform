import cpmpy as cp
import numpy as np

def build_model(data):
    # Data unpacking
    at_most   = data["at_most"]
    per_slots = data["per_slots"]
    demand    = data["demand"]
    requires  = data["requires"]   # shape (n_types, n_options)

    n_cars    = sum(demand)
    n_options = len(at_most)
    n_types   = len(demand)

    # Decision variables
    # assign[car, type] = 1 iff car 'car' is of type 'type'
    assign = cp.boolvar(shape=(n_cars, n_types), name="assign")
    # setup[car, option] = 1 iff car 'car' requires option 'option'
    setup  = cp.boolvar(shape=(n_cars, n_options), name="setup")

    model = cp.Model()

    # 1. Each car gets exactly one type
    model += [cp.sum(assign[car, :]) == 1 for car in range(n_cars)]

    # 2. Demand satisfaction for each type
    model += [cp.sum(assign[:, t]) == demand[t] for t in range(n_types)]

    # 3. Link assign to setup using linear equations
    #    For each car and option: setup[car,o] = sum_t assign[car,t] * requires[t,o]
    for car in range(n_cars):
        for o in range(n_options):
            coeffs = [requires[t][o] for t in range(n_types)]
            model += (setup[car, o] == cp.sum(assign[car, :] * coeffs))

    # 4. Capacity constraints (sliding window)
    for o in range(n_options):
        win   = per_slots[o]
        limit = at_most[o]
        for s in range(n_cars - win + 1):
            model += (cp.sum(setup[s:s+win, o]) <= limit)

    # Extractor: reconstruct sequence from assignment matrix
    def extractor():
        sol_assign = assign.value()
        sequence = [int(np.argmax(sol_assign[i])) for i in range(n_cars)]
        return {"sequence": sequence}

    return model, extractor