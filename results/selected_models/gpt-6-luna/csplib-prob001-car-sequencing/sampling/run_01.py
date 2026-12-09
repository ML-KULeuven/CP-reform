import cpmpy as cp


def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)

    # Types with identical option requirements are interchangeable for
    # sequencing purposes, so model them as one configuration.
    groups_by_pattern = {}
    for t, row in enumerate(requires):
        if demand[t] > 0:
            pattern = tuple(row)
            groups_by_pattern.setdefault(pattern, []).append(t)

    patterns = list(groups_by_pattern.keys())
    group_types = [groups_by_pattern[p] for p in patterns]
    group_demand = [sum(demand[t] for t in types) for types in group_types]
    n_groups = len(patterns)

    model = cp.Model()

    assigned = cp.boolvar(shape=(n_cars, n_groups), name="assigned")

    for s in range(n_cars):
        model += cp.sum(assigned[s, :]) == 1

    for g in range(n_groups):
        model += cp.sum(assigned[:, g]) == group_demand[g]

    for o in range(n_options):
        requiring_groups = [g for g in range(n_groups) if patterns[g][o] == 1]
        for start in range(n_cars - per_slots[o] + 1):
            model += (
                cp.sum(assigned[start:start + per_slots[o], requiring_groups])
                <= at_most[o]
            )

    def extractor():
        group_sequence = [
            next(g for g in range(n_groups) if assigned[s, g].value())
            for s in range(n_cars)
        ]

        remaining_types = [
            list(types) for types in group_types
        ]
        remaining_counts = [
            {t: demand[t] for t in types} for types in group_types
        ]
        sequence = []

        for g in group_sequence:
            chosen = next(
                t for t in remaining_types[g]
                if remaining_counts[g][t] > 0
            )
            sequence.append(chosen)
            remaining_counts[g][chosen] -= 1

        return {"sequence": sequence}

    return model, extractor