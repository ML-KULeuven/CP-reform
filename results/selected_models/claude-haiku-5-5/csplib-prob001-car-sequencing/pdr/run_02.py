import cpmpy as cp

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    sig_of_type = []
    sig_index = {}
    sigs = []
    for t in range(n_types):
        key = tuple(requires[t][o] for o in range(n_options))
        if key not in sig_index:
            sig_index[key] = len(sigs)
            sigs.append(key)
        sig_of_type.append(sig_index[key])
    n_sigs = len(sigs)

    sig_demand = [0] * n_sigs
    for t in range(n_types):
        sig_demand[sig_of_type[t]] += demand[t]

    y = cp.boolvar(shape=(n_sigs, n_cars), name="y")

    model = cp.Model()

    for s in range(n_cars):
        model += cp.sum(y[:, s]) == 1

    for k in range(n_sigs):
        model += cp.sum(y[k, :]) == sig_demand[k]

    setup = []
    for o in range(n_options):
        req_sigs = [k for k in range(n_sigs) if sigs[k][o] == 1]
        row = []
        for p in range(n_cars):
            row.append(cp.sum([y[k, p] for k in req_sigs]) if req_sigs else 0)
        setup.append(row)

    for o in range(n_options):
        w = per_slots[o]
        if w > n_cars:
            continue
        for s in range(n_cars - w + 1):
            model += cp.sum(setup[o][s:s + w]) <= at_most[o]

    members = [[t for t in range(n_types) if sig_of_type[t] == k] for k in range(n_sigs)]

    def extractor():
        # Decode signature index per position from the one-hot solution
        y_val = y.value()
        sig_vals = []
        for s in range(n_cars):
            k_found = 0
            for k in range(n_sigs):
                if int(y_val[k][s]) == 1:
                    k_found = k
                    break
            sig_vals.append(k_found)
        queues = []
        for k in range(n_sigs):
            q = []
            for t in members[k]:
                q.extend([t] * demand[t])
            queues.append(q)
        counters = [0] * n_sigs
        seq = []
        for k in sig_vals:
            seq.append(queues[k][counters[k]])
            counters[k] += 1
        return {"sequence": seq}

    return model, extractor