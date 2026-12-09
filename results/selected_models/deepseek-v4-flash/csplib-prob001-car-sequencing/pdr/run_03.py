import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Car sequencing model using matrix multiplication to directly express option requirements.
    Returns (model, extractor) where extractor() returns {"sequence": list}.
    """
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Binary variable matrix: pos[i,t] == 1 iff car i is type t
    pos = cp.boolvar(shape=(n_cars, n_types), name="pos")
    model = cp.Model()

    # Exactly one type per position
    model += [cp.sum(pos[i, :]) == 1 for i in range(n_cars)]

    # Total count of each type equals demand
    model += [cp.sum(pos[:, t]) == demand[t] for t in range(n_types)]

    # Compute option indicator via matrix product (no new variables)
    requires_np = np.array(requires, dtype=int)  # (n_types, n_options)
    # opt_expr[i, o] = sum_t pos[i,t] * requires[t,o]   -> boolean (0/1) because row sum = 1
    opt_expr = cp.cpm_array(np.dot(pos, requires_np))

    # Sliding window capacity constraints (per option)
    for o in range(n_options):
        L = per_slots[o]
        max_opt = at_most[o]
        for s in range(n_cars - L + 1):
            model += (cp.sum(opt_expr[s:s+L, o]) <= max_opt)

    # Extractor: recover sequence from pos
    def extractor():
        seq = []
        for i in range(n_cars):
            row = pos[i].value()
            seq.append(int(np.flatnonzero(row)[0]))
        return {"sequence": seq}

    return model, extractor