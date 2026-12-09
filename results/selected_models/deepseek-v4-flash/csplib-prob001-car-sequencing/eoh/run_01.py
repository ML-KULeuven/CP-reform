import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Builds a car sequencing model using a boolean assignment viewpoint.
    Returns (model, extractor) with semantic equivalence to the baseline.
    """
    # --- Unpack data ---
    at_most   = data["at_most"]          # per option
    per_slots = data["per_slots"]        # per option
    demand    = data["demand"]           # per car type
    requires  = data["requires"]         # matrix: n_types × n_options (0/1)

    n_cars    = sum(demand)
    n_options = len(at_most)
    n_types   = len(demand)

    # Pre‑compute, for each option, the list of car types that require it
    req_types = [[t for t in range(n_types) if requires[t][o] == 1]
                 for o in range(n_options)]

    # --- Decision variables ---
    # x[p,t] = 1 iff car at position p is of type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    model = cp.Model()

    # --- Demand constraints ---
    # Each position gets exactly one car type
    model += [cp.sum(x[p, :]) == 1 for p in range(n_cars)]

    # Each car type appears exactly its demand times
    model += [cp.sum(x[:, t]) == demand[t] for t in range(n_types)]

    # --- Capacity constraints (sliding windows) ---
    for o in range(n_options):
        window_len = per_slots[o]
        max_per_window = at_most[o]
        types_requiring_o = req_types[o]   # list of type indices

        for s in range(n_cars - window_len + 1):
            # Sum of x[p,t] over positions p in the window and types t that require option o
            window_sum = cp.sum(
                [x[p, t] for p in range(s, s + window_len) for t in types_requiring_o]
            )
            model += (window_sum <= max_per_window)

    # --- Extractor: recover sequence from the boolean matrix ---
    def extractor():
        # Each row has exactly one True; argmax gives the assigned type.
        seq = np.argmax(x.value(), axis=1).tolist()
        return {"sequence": seq}

    return model, extractor