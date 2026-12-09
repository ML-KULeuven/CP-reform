import cpmpy as cp


def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_options = len(at_most)

    # Group positive-demand types that have identical option requirements.
    pattern_to_types = {}
    for t, qty in enumerate(demand):
        if qty > 0:
            pattern = tuple(requires[t])
            pattern_to_types.setdefault(pattern, []).append(t)

    patterns = list(pattern_to_types.keys())
    n_patterns = len(patterns)
    group_demand = [
        sum(demand[t] for t in pattern_to_types[pattern])
        for pattern in patterns
    ]

    # x[s, p] means position s has option-pattern group p.
    x = cp.boolvar(shape=(n_cars, n_patterns), name="group_at")

    model = cp.Model()

    for s in range(n_cars):
        model += cp.sum(x[s, :]) == 1

    for p in range(n_patterns):
        model += cp.sum(x[:, p]) == group_demand[p]

    for o in range(n_options):
        relevant_patterns = [
            p for p, pattern in enumerate(patterns) if pattern[o] == 1
        ]
        for start in range(n_cars - per_slots[o] + 1):
            model += cp.sum(
                x[s, p]
                for s in range(start, start + per_slots[o])
                for p in relevant_patterns
            ) <= at_most[o]

    def extractor():
        remaining = {p: list(pattern_to_types[pattern]) for p, pattern in enumerate(patterns)}
        used = {p: 0 for p in range(n_patterns)}
        sequence = []

        for s in range(n_cars):
            p = next(p for p in range(n_patterns) if x[s, p].value())
            type_list = remaining[p]
            while used[p] >= demand[type_list[0]]:
                type_list.pop(0)
                used[p] = 0
            t = type_list[0]
            sequence.append(t)
            used[p] += 1

        return {"sequence": sequence}

    return model, extractor