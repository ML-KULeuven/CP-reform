import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Car sequencing problem – position‑based Boolean viewpoint.
    Eliminates element constraints and setup variables.
    """
    # 1. Unpack parameters
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]  # list of lists (n_types × n_options)

    # 2. Derived parameters
    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # 3. Decision variables: x[p][t] = 1 iff car at position p is type t
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    # 4. Build model
    model = cp.Model()

    # One type per position
    for p in range(n_cars):
        model += cp.sum(x[p, :]) == 1

    # Demand satisfaction
    for t in range(n_types):
        model += cp.sum(x[:, t]) == demand[t]

    # Capacity constraints: for each option o, in every consecutive per_slots[o] positions,
    # at most at_most[o] cars require that option.
    for o in range(n_options):
        # Precompute which types require this option
        requiring_types = [t for t in range(n_types) if requires[t][o] == 1]
        if not requiring_types:
            continue  # no car requires this option, constraint is vacuous
        window_size = per_slots[o]
        max_allowed = at_most[o]
        for s in range(n_cars - window_size + 1):
            # Sum over all positions in the window and all requiring types
            model += (cp.sum([x[p, t] for p in range(s, s + window_size) for t in requiring_types])
                      <= max_allowed)

    # Extractor: recover sequence from assignment matrix
    def extractor():
        seq = []
        for p in range(n_cars):
            vals = x[p].value()
            # Exactly one entry is True, argmax gives its index
            seq.append(int(np.argmax(vals)))
        return {"sequence": seq}

    return model, extractor