import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Builds a car sequencing model using a boolean assignment matrix.
    Eliminates 'setup' variables and channels directly through linear sums.
    """
    # Unpack data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]  # list of lists: shape (n_types, n_options)

    n_cars = sum(demand)
    n_types = len(demand)
    n_options = len(at_most)

    # Convert requires to numpy for easy indexing
    req = np.array(requires, dtype=int)

    # Decision variables: assign[p,t] = 1 iff position p gets car type t
    assign = cp.boolvar(shape=(n_cars, n_types), name="assign")

    model = cp.Model()

    # Exactly one car type per position
    for p in range(n_cars):
        model += cp.sum(assign[p, :]) == 1

    # Demand satisfaction per car type
    for t in range(n_types):
        model += cp.sum(assign[:, t]) == demand[t]

    # Sliding window capacity constraints (no setup variables)
    for o in range(n_options):
        window = per_slots[o]
        limit = at_most[o]
        for s in range(n_cars - window + 1):
            # Linear expression: sum over positions in window of (car requires option o)
            num_in_window = cp.sum(
                cp.sum(req[t, o] * assign[p, t] for t in range(n_types))
                for p in range(s, s + window)
            )
            model += num_in_window <= limit

    def extractor():
        # Retrieve assignment values
        assign_val = assign.value()
        # Sequence: for each position, the type index (argmax, since exactly one True)
        seq = np.argmax(assign_val, axis=1).tolist()
        return {"sequence": seq}

    return model, extractor