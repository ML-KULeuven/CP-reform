import cpmpy as cp
import numpy as np

def build_model(data):
    # Unpack parameters
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Pre‑compute option requirements per type (constant)
    requires_arr = np.array(requires, dtype=int)  # shape (n_types, n_options)

    # Decision variables: X[i,t] = 1 iff car i is of type t
    X = cp.boolvar(shape=(n_cars, n_types), name="X")

    model = cp.Model()

    # Exactly one type per car
    model += [cp.sum(X[i, :]) == 1 for i in range(n_cars)]

    # Demand satisfaction for each type
    model += [cp.sum(X[:, t]) == demand[t] for t in range(n_types)]

    # Capacity constraints for each option over all sliding windows
    for o in range(n_options):
        window = per_slots[o]
        for s in range(n_cars - window + 1):
            # Sum over cars in the window: Σ_car Σ_type requires[t][o] * X[car,t]
            expr = 0
            for k in range(window):
                car = s + k
                expr += cp.sum([requires_arr[t, o] * X[car, t] for t in range(n_types)])
            model += (expr <= at_most[o])

    def extractor():
        # Derive the sequence: for each car, pick the type with X = True
        seq = np.argmax(X.value(), axis=1).tolist()
        return {"sequence": seq}

    return model, extractor