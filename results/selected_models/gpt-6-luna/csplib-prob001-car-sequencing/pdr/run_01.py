import cpmpy as cp

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Group types that have identical option requirements.
    groups_by_signature = {}
    for t in range(n_types):
        signature = tuple(int(requires[t][o]) for o in range(n_options))
        groups_by_signature.setdefault(signature, []).append(t)

    signatures = list(groups_by_signature.keys())
    group_types = [groups_by_signature[sig] for sig in signatures]
    n_groups = len(signatures)
    group_demand = [sum(demand[t] for t in types) for types in group_types]

    # assign[s, g] is true iff position s uses signature group g.
    assign = cp.boolvar(shape=(n_cars, n_groups), name="signature_assign")
    model = cp.Model()

    for s in range(n_cars):
        model += cp.sum(assign[s, :]) == 1

    for g in range(n_groups):
        model += cp.sum(assign[:, g]) == group_demand[g]

    for o in range(n_options):
        window_size = per_slots[o]
        requiring_groups = [
            g for g, signature in enumerate(signatures) if signature[o]
        ]
        for start in range(n_cars - window_size + 1):
            model += cp.sum(
                assign[s, g]
                for s in range(start, start + window_size)
                for g in requiring_groups
            ) <= at_most[o]

    def extractor():
        values = assign.value()
        sequence = [None] * n_cars

        for g, types in enumerate(group_types):
            positions = [
                s for s in range(n_cars)
                if values[s][g]
            ]
            offset = 0
            for t in types:
                count = demand[t]
                for s in positions[offset:offset + count]:
                    sequence[s] = t
                offset += count

        return {"sequence": sequence}

    return model, extractor