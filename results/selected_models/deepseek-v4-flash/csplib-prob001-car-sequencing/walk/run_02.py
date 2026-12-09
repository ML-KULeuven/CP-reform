import cpmpy as cp
import numpy as np

def build_model(data):
    # 1. Unpack input
    at_most  = data["at_most"]
    per_slots = data["per_slots"]
    demand   = data["demand"]
    requires = data["requires"]

    # 2. Derived constants
    n_cars    = sum(demand)
    n_options = len(at_most)
    n_types   = len(demand)

    # 3. Decision variable: M[t][p] = 1 iff car type t is at position p
    M = cp.boolvar(shape=(n_types, n_cars), name="M")

    # 4. Model
    model = cp.Model()

    # Each position is occupied by exactly one car type
    model += [cp.sum(M[:, p]) == 1 for p in range(n_cars)]

    # Each car type appears exactly its demand
    model += [cp.sum(M[t, :]) == demand[t] for t in range(n_types)]

    # Capacity constraints: for each option, in every sliding window of size per_slots[o],
    # at most at_most[o] cars requiring that option
    for o in range(n_options):
        # Indices of types that require option o
        req_types = [t for t in range(n_types) if requires[t][o] == 1]
        if not req_types:
            continue  # no type needs this option → never violated
        for s in range(n_cars - per_slots[o] + 1):
            # Sum over the (req_types, window) submatrix of M
            model += (cp.sum(M[req_types, s:s + per_slots[o]]) <= at_most[o])

    # 5. Extractor: reconstruct the sequence from M values
    def extractor():
        vals = M.value()
        if vals is None:
            return None
        sequence = []
        for p in range(n_cars):
            for t in range(n_types):
                if vals[t, p]:          # True → car of type t at position p
                    sequence.append(t)
                    break
        return {"sequence": sequence}

    return model, extractor