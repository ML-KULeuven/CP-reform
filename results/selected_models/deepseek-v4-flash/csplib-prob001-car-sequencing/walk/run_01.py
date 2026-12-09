import cpmpy as cp

def build_model(data):
    # ---------- data unpacking ----------
    at_most   = data["at_most"]
    per_slots = data["per_slots"]
    demand    = data["demand"]
    requires  = data["requires"]          # shape (n_types, n_options)

    n_cars    = sum(demand)
    n_options = len(at_most)
    n_types   = len(demand)

    # ---------- decision variables ----------
    # binary matrix sel[i][t] == 1 iff car position i is of type t
    sel = cp.boolvar(shape=(n_cars, n_types), name="sel")

    model = cp.Model()

    # ---------- exactly one car type per position ----------
    model += [cp.sum(sel[i, :]) == 1 for i in range(n_cars)]

    # ---------- demand constraints ----------
    for t in range(n_types):
        model += cp.sum(sel[:, t]) == demand[t]

    # ---------- capacity constraints (sliding window) ----------
    for o in range(n_options):
        L = per_slots[o]
        K = at_most[o]
        # For each window start s, the sum of option demands in the window must be <= K
        for s in range(n_cars - L + 1):
            # sum over cars i in window [s, s+L-1] and types t that require option o
            # i.e., sum_{i=s}^{s+L-1} sum_{t: requires[t][o]==1} sel[i][t] <= K
            window_sum = cp.sum(sel[s:s+L, :] * cp.cpm_array([requires[t][o] for t in range(n_types)]))
            model += window_sum <= K

    # ---------- extractor ----------
    def extractor():
        vals = sel.value()
        # sequence[i] = argmax over t (which is exactly the type where sel[i][t]==1)
        sequence = [int(vals[i].tolist().index(1)) for i in range(n_cars)]
        return {"sequence": sequence}

    return model, extractor