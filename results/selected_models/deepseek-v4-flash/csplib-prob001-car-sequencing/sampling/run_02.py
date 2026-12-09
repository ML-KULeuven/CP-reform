import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Car sequencing problem – one‑hot encoding (no element constraints).
    Returns model and extractor.
    """
    # 1. Unpack parameters
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]          # list of lists of 0/1

    # 2. Derived parameters
    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # 3. Decision variables: one‑hot matrix x[p,t]
    x = cp.boolvar(shape=(n_cars, n_types), name="x")

    # 4. Model definition
    model = cp.Model()

    # One‑hot per position
    model += [cp.sum(x[p, :]) == 1 for p in range(n_cars)]

    # Demand satisfaction
    model += [cp.sum(x[:, t]) == demand[t] for t in range(n_types)]

    # Sliding window capacity constraints
    for o in range(n_options):
        L = per_slots[o]
        K = at_most[o]
        # Pre‑compute coefficients for this option: coeff[t] = 1 if type t requires option o
        coeff = [requires[t][o] for t in range(n_types)]
        for s in range(n_cars - L + 1):
            # sum over positions in window [s, s+L-1] of sum_t coeff[t] * x[p,t]
            window_vars = []
            for p in range(s, s + L):
                window_vars.append(cp.sum([coeff[t] * x[p, t] for t in range(n_types)]))
            model += (cp.sum(window_vars) <= K)

    # 5. Extractor: map one‑hot matrix to integer sequence
    def extractor():
        xval = x.value()                         # numpy array bool
        sequence = np.argmax(xval, axis=1).tolist()   # per position, index of True
        return {"sequence": sequence}

    return model, extractor