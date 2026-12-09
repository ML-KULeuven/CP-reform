import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Car sequencing problem reformulated with a Boolean assignment matrix.
    """
    # Unpack data
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    # Derived parameters
    n_types = len(demand)
    n_options = len(at_most)
    n_cars = sum(demand)

    # Convert requires to numpy array for efficient broadcasting
    requires_np = np.array(requires, dtype=int)  # shape (n_types, n_options)

    # Decision variable: X[p,t] = 1 if car at position p is of type t
    X = cp.boolvar(shape=(n_cars, n_types), name="X")

    model = cp.Model()

    # --- Constraints ---

    # Each position must have exactly one car type
    for p in range(n_cars):
        model += (cp.sum(X[p, :]) == 1)

    # Demand for each car type must be satisfied
    for t in range(n_types):
        model += (cp.sum(X[:, t]) == demand[t])

    # Capacity constraints: in every window of size per_slots[o],
    # at most at_most[o] cars can require option o.
    for o in range(n_options):
        limit = at_most[o]
        window_size = per_slots[o]
        # requires column for this option, as a constant vector
        req_col = requires_np[:, o]  # shape (n_types,)
        for s in range(n_cars - window_size + 1):
            # Sum over window: for each position p in [s, s+window_size-1],
            # X[p,:] * req_col gives the (scalar) indicator whether the car at p requires option o.
            # cp.sum of all these scalar products equals the total count.
            model += (cp.sum(X[s:s+window_size, :] * req_col) <= limit)

    # --- Extractor ---
    def extractor():
        # Get the solution values of X (n_cars x n_types matrix)
        Xval = X.value()
        # For each position, pick the type with value 1
        seq = [int(np.where(row)[0][0]) for row in Xval]
        return {"sequence": seq}

    return model, extractor