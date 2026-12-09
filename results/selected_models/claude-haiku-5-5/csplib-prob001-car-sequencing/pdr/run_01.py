import cpmpy as cp
import numpy as np

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Signatures = distinct requirement rows (profiles); demand aggregated per signature
    sig_index = {}
    sigs = []
    type_to_sig = []
    for t in range(n_types):
        key = tuple(int(requires[t][o]) for o in range(n_options))
        if key not in sig_index:
            sig_index[key] = len(sigs)
            sigs.append(key)
        type_to_sig.append(sig_index[key])
    n_sig = len(sigs)

    sig_demand = [0] * n_sig
    for t in range(n_types):
        sig_demand[type_to_sig[t]] += demand[t]

    req_sig = [[g for g in range(n_sig) if sigs[g][o]] for o in range(n_options)]

    z = cp.boolvar(shape=(n_cars, n_sig), name="z")
    h = cp.boolvar(shape=(n_cars, n_options), name="h")

    model = cp.Model()

    for s in range(n_cars):
        model += cp.sum(z[s, :]) == 1

    for g in range(n_sig):
        model += cp.sum(z[:, g]) == sig_demand[g]

    for s in range(n_cars):
        for o in range(n_options):
            if req_sig[o]:
                model += h[s, o] == cp.sum([z[s, g] for g in req_sig[o]])
            else:
                model += h[s, o] == 0

    for o in range(n_options):
        if not req_sig[o]:
            continue
        w = per_slots[o]
        for s in range(n_cars - w + 1):
            model += cp.sum(h[s:s + w, o]) <= at_most[o]

    def extractor():
        vals = np.array(z.value(), dtype=int)
        sig_at = [int(np.argmax(vals[s, :])) for s in range(n_cars)]
        remaining = {g: [] for g in range(n_sig)}
        for t in range(n_types):
            remaining[type_to_sig[t]].extend([t] * demand[t])
        ptr = [0] * n_sig
        seq = []
        for s in range(n_cars):
            g = sig_at[s]
            seq.append(remaining[g][ptr[g]])
            ptr[g] += 1
        return {"sequence": seq}

    return model, extractor