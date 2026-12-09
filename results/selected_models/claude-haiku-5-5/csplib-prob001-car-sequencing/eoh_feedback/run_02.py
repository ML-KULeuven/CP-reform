import cpmpy as cp
import numpy as np

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    req = np.array(requires, dtype=int).reshape(n_types, n_options)

    # Only Boolean decision variables: one-hot slot/type indicators and option bits
    pos = cp.boolvar(shape=(n_cars, n_types), name="pos")
    setup = cp.boolvar(shape=(n_cars, n_options), name="setup")

    model = cp.Model()

    # Each slot holds exactly one car type
    for s in range(n_cars):
        model += (cp.sum(pos[s, :]) == 1)

    # Demand: number of slots per type
    for t in range(n_types):
        model += (cp.sum(pos[:, t]) == demand[t])

    # Option bits determined by the chosen type
    for s in range(n_cars):
        for o in range(n_options):
            model += (setup[s, o] == cp.sum([pos[s, t] for t in range(n_types) if req[t, o]]))

    # Capacity: at most at_most[o] cars requiring option o in any window of per_slots[o]
    for o in range(n_options):
        w = per_slots[o]
        for s in range(n_cars - w + 1):
            model += (cp.sum(setup[s:s + w, o]) <= at_most[o])

    def extractor():
        pos_val = np.array([[int(pos[s, t].value()) for t in range(n_types)]
                            for s in range(n_cars)])
        seq = [int(np.argmax(pos_val[s])) for s in range(n_cars)]
        return {"sequence": seq}

    return model, extractor