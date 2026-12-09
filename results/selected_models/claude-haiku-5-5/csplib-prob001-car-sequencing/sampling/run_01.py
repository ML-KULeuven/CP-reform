import cpmpy as cp

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # One-hot Boolean viewpoint: x[s, t] = 1 iff slot s holds car type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    model = cp.Model()

    # Exactly one type per slot
    for s in range(n_cars):
        model += cp.sum(x[s, :]) == 1

    # Demand per type
    for t in range(n_types):
        model += cp.sum(x[:, t]) == demand[t]

    # Setup (option requirement) as linear sum of one-hot columns
    setup = cp.boolvar(shape=(n_cars, n_options), name="setup")
    for s in range(n_cars):
        for o in range(n_options):
            model += setup[s, o] == cp.sum([requires[t][o] * x[s, t] for t in range(n_types)])

    # Capacity: at most at_most[o] cars with option o in any window of per_slots[o]
    for o in range(n_options):
        for s in range(n_cars - per_slots[o] + 1):
            model += cp.sum(setup[s:s + per_slots[o], o]) <= at_most[o]

    def extractor():
        seq = []
        for s in range(n_cars):
            t_val = 0
            for t in range(n_types):
                if x[s, t].value():
                    t_val = t
                    break
            seq.append(int(t_val))
        return {"sequence": seq}

    return model, extractor