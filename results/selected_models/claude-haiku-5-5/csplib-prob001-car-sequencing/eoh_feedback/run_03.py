import cpmpy as cp

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # One-hot viewpoint: x[s, t] = 1 iff slot s carries car type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    # Option indicator per slot (linear in x, constants known up front)
    setup = cp.boolvar(shape=(n_cars, n_options), name="setup")

    model = cp.Model()

    # Each slot holds exactly one car type
    for s in range(n_cars):
        model += cp.sum(x[s, :]) == 1

    # Demand per type
    for t in range(n_types):
        model += cp.sum(x[:, t]) == demand[t]

    # Channel setup with the one-hot assignment (no variable indexing)
    for s in range(n_cars):
        for o in range(n_options):
            req_types = [t for t in range(n_types) if requires[t][o] == 1]
            if req_types:
                model += setup[s, o] == cp.sum([x[s, t] for t in req_types])
            else:
                model += setup[s, o] == 0

    # Sliding-window capacity: at most at_most[o] cars needing option o per window
    for o in range(n_options):
        for s in range(n_cars - per_slots[o] + 1):
            model += cp.sum(setup[s:s + per_slots[o], o]) <= at_most[o]

    def extractor():
        seq = []
        for s in range(n_cars):
            val = 0
            for t in range(n_types):
                if x[s, t].value():
                    val = t
                    break
            seq.append(int(val))
        return {"sequence": seq}

    return model, extractor