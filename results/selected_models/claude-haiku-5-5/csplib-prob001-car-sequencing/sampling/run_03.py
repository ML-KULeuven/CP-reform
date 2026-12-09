import cpmpy as cp

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # One-hot assignment: x[s,t] = 1 iff slot s holds a car of type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    model = cp.Model()

    # Each slot holds exactly one car type
    model += [cp.sum(x[s, :]) == 1 for s in range(n_cars)]

    # Demand per type
    model += [cp.sum(x[:, t]) == demand[t] for t in range(n_types)]

    # Option requirement per slot as a linear expression over type booleans
    setup = [
        [cp.sum([requires[t][o] * x[s, t] for t in range(n_types) if requires[t][o]])
         for o in range(n_options)]
        for s in range(n_cars)
    ]

    # Capacity: at most at_most[o] cars requiring option o in any window of per_slots[o]
    for o in range(n_options):
        for s in range(n_cars - per_slots[o] + 1):
            model += (cp.sum([setup[k][o] for k in range(s, s + per_slots[o])]) <= at_most[o])

    # Sequence as integer expression, for extraction only
    sequence_expr = [cp.sum([t * x[s, t] for t in range(n_types)]) for s in range(n_cars)]

    def extractor():
        return {"sequence": [int(e.value()) for e in sequence_expr]}

    return model, extractor