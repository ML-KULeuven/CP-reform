import cpmpy as cp
import numpy as np

def build_model(data):
    # -------- Unpack ----------
    at_most   = data["at_most"]
    per_slots = data["per_slots"]
    demand    = data["demand"]
    requires  = np.array(data["requires"], dtype=int)   # (n_types, n_options)

    n_cars    = sum(demand)
    n_options = len(at_most)
    n_types   = len(demand)

    # -------- Variable: binary assignment matrix ----------
    # X[p,t] = 1 iff car at position p is of type t
    X = cp.boolvar(shape=(n_cars, n_types), name="X")

    model = cp.Model()

    # -------- Exactly one type per position ----------
    model += [cp.sum(X[p, :]) == 1 for p in range(n_cars)]

    # -------- Demand per type ----------
    for t in range(n_types):
        model += (cp.sum(X[:, t]) == demand[t])

    # -------- Sliding-window capacity constraints (direct encoding) ----------
    for o in range(n_options):
        L = per_slots[o]
        K = at_most[o]
        # Precompute the column of the requires matrix for option o
        req_col = requires[:, o]   # shape (n_types,)
        for s in range(n_cars - L + 1):
            # Sum of X over window [s, s+L) weighted by req_col
            window_sum = cp.sum(X[s:s+L, :] * req_col)
            model += (window_sum <= K)

    # -------- Extractor ----------
    def extractor():
        vals = X.value()
        seq = [int(np.argmax(vals[p, :])) for p in range(n_cars)]
        return {"sequence": seq}

    return model, extractor