import cpmpy as cp

def build_model(data):
    """
    Car sequencing using a binary matrix representation.
    Input keys: 'at_most', 'per_slots', 'demand', 'requires'.
    Returns (model, extractor) with extractor producing {'sequence': [...]}.
    """
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]          # list of lists, shape (n_types, n_options)

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Decision variable: pos_type[t, i] = 1 if car type t is at position i
    pos_type = cp.boolvar(shape=(n_types, n_cars), name="pos_type")

    model = cp.Model()

    # 1. Each position has exactly one car type
    for i in range(n_cars):
        model += (cp.sum(pos_type[:, i]) == 1)

    # 2. Demand for each car type
    for t in range(n_types):
        model += (cp.sum(pos_type[t, :]) == demand[t])

    # 3. Capacity constraints per option and sliding window
    for o in range(n_options):
        window_len = per_slots[o]
        capacity = at_most[o]
        # Types that require this option
        req_types = [t for t in range(n_types) if requires[t][o] == 1]
        if not req_types:
            continue  # no car requires this option → constraint is automatically satisfied
        for start in range(n_cars - window_len + 1):
            # Sum over all req_types and positions in the window
            model += (
                cp.sum([pos_type[t, start + i] for t in req_types for i in range(window_len)])
                <= capacity
            )

    # Extractor: read the car type at each position
    def extractor():
        seq = []
        for i in range(n_cars):
            for t in range(n_types):
                if pos_type[t, i].value() == 1:
                    seq.append(t)
                    break
        return {"sequence": seq}

    return model, extractor