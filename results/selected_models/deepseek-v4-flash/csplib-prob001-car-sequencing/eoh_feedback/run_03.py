import cpmpy as cp
import numpy as np

def build_model(data):
    # 1. Unpack parameters
    at_most   = data["at_most"]
    per_slots = data["per_slots"]
    demand    = data["demand"]
    requires  = data["requires"]

    # 2. Derived parameters
    n_cars    = sum(demand)
    n_options = len(at_most)
    n_types   = len(demand)

    # 3. Decision variables: x[p,t] = 1 iff position p is of type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    # Pre‑compute requirement masks for each option (as numpy arrays)
    masks = np.array(requires, dtype=int).T   # shape (n_options, n_types)

    model = cp.Model()

    # 4. Exactly one car type per position
    for p in range(n_cars):
        model += cp.sum(x[p, :]) == 1

    # 5. Demand satisfaction for each car type
    for t in range(n_types):
        model += cp.sum(x[:, t]) == demand[t]

    # 6. Capacity constraints: at most `at_most[o]` cars in every window of size `per_slots[o]`
    for o in range(n_options):
        window_len = per_slots[o]
        limit = at_most[o]
        mask = masks[o]  # 1D array of length n_types

        # No car type requires this option → constraint is trivially satisfied
        if not np.any(mask):
            continue

        for s in range(n_cars - window_len + 1):
            # Sum over the window: matrix slice times mask, then total sum
            window_sum = cp.sum(x[s:s+window_len, :] * mask)
            model += window_sum <= limit

    # 7. Extractor: retrieve the sequence of car types
    def extractor():
        x_val = x.value()
        # each row is one‑hot, argmax gives the car type
        seq = [int(np.argmax(x_val[p])) for p in range(n_cars)]
        return {"sequence": seq}

    return model, extractor