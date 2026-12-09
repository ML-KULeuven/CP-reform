import cpmpy as cp

def build_model(data):
    """
    Car sequencing via requirement-signature groups. Types with identical
    option requirements are merged into one group with aggregate demand.
    Capacity windows are cardinality constraints over option indicators
    channelled from group one-hot variables. Extraction expands groups back
    to concrete types in index order.
    Same inputs/outputs as the baseline.
    """
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Group types by requirement signature
    sig_index = {}
    groups = []        # list of (signature tuple, [types])
    for t in range(n_types):
        sig = tuple(int(requires[t][o]) for o in range(n_options))
        if sig not in sig_index:
            sig_index[sig] = len(groups)
            groups.append((sig, []))
        groups[sig_index[sig]][1].append(t)

    n_groups = len(groups)
    group_demand = [sum(demand[t] for t in types) for _, types in groups]

    y = cp.boolvar(shape=(n_cars, n_groups), name="y")
    c = cp.boolvar(shape=(n_cars, n_options), name="c")

    model = cp.Model()

    # One group per position
    for s in range(n_cars):
        model += cp.sum(y[s, :]) == 1

    # Aggregate demand per group
    for g in range(n_groups):
        model += cp.sum(y[:, g]) == group_demand[g]

    # Option channel
    for s in range(n_cars):
        for o in range(n_options):
            gs = [g for g in range(n_groups) if groups[g][0][o] == 1]
            if not gs:
                model += c[s, o] == 0
            else:
                model += c[s, o] == cp.sum([y[s, g] for g in gs])

    # Sliding-window capacity
    for o in range(n_options):
        w = per_slots[o]
        for s in range(n_cars - w + 1):
            model += cp.sum(c[s:s + w, o]) <= at_most[o]

    def extractor():
        yv = y.value()
        # Per-group queues of concrete types in index order
        queues = [list(types) for _, types in groups]
        # Concrete types expanded in order of group demand per type
        remaining = [list() for _ in groups]
        for g, (_, types) in enumerate(groups):
            for t in types:
                remaining[g].extend([t] * demand[t])
        vals = []
        for s in range(n_cars):
            g_pick = None
            for g in range(n_groups):
                if yv[s][g]:
                    g_pick = g
                    break
            vals.append(remaining[g_pick].pop(0))
        return {"sequence": vals}

    return model, extractor