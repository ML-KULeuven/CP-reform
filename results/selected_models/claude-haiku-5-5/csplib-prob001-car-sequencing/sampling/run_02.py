import cpmpy as cp

def build_model(data):
    """
    Car sequencing, one-hot position/type viewpoint.
    Same input contract and JSON output as the baseline.
    """
    # 1. Unpack parameters
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    # 2. Derived parameters
    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # 3. Decision variables
    # x[s, t] = 1 iff position s is assigned car type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")
    # setup[s, o] = 1 iff position s requires option o
    setup = cp.boolvar(shape=(n_cars, n_options), name="setup")

    model = cp.Model()

    # Each position holds exactly one car type
    for s in range(n_cars):
        model += (cp.sum(x[s, :]) == 1)

    # Demand per car type
    for t in range(n_types):
        model += (cp.sum(x[:, t]) == demand[t])

    # Option requirement is a linear function of the one-hot type choice
    for s in range(n_cars):
        for o in range(n_options):
            model += (setup[s, o] == cp.sum([int(requires[t][o]) * x[s, t] for t in range(n_types)]))

    # Capacity: at most at_most[o] cars requiring option o in any window of per_slots[o]
    for o in range(n_options):
        for s in range(n_cars - per_slots[o] + 1):
            model += (cp.sum(setup[s:s + per_slots[o], o]) <= at_most[o])

    # 4. Extractor: recover type index per position from one-hot x
    def extractor():
        seq = []
        for s in range(n_cars):
            val = None
            for t in range(n_types):
                if x[s, t].value():
                    val = t
                    break
            seq.append(int(val))
        return {"sequence": seq}

    return model, extractor