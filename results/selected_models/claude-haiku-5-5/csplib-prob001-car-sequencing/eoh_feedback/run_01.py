import cpmpy as cp

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # x[s, t] = 1 iff position s holds car type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    model = cp.Model()

    # Each position holds exactly one car type
    for s in range(n_cars):
        model += (cp.sum([x[s, t] for t in range(n_types)]) == 1)

    # Demand satisfaction (linear counts)
    for t in range(n_types):
        model += (cp.sum([x[s, t] for s in range(n_cars)]) == demand[t])

    # Capacity constraints as linear pseudo-Boolean sums over windows
    for o in range(n_options):
        req_types = [t for t in range(n_types) if requires[t][o] == 1]
        if not req_types:
            continue
        for s in range(n_cars - per_slots[o] + 1):
            terms = [x[p, t] for p in range(s, s + per_slots[o]) for t in req_types]
            model += (cp.sum(terms) <= at_most[o])

    def extractor():
        seq = []
        for s in range(n_cars):
            vals = [x[s, t].value() for t in range(n_types)]
            seq.append(int(vals.index(max(vals))))
        return {"sequence": seq}

    return model, extractor