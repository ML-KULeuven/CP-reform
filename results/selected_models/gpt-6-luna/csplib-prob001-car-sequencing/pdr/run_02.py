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
    pattern_to_types = {}
    for t in range(n_types):
        pattern = tuple(requires[t])
        pattern_to_types.setdefault(pattern, []).append(t)

    patterns = list(pattern_to_types.keys())
    n_patterns = len(patterns)
    pattern_demand = [
        sum(demand[t] for t in pattern_to_types[p])
        for p in patterns
    ]

    # assign[g, s] is true iff position s has requirements pattern g.
    assign = cp.boolvar(shape=(n_patterns, n_cars), name="assign")
    model = cp.Model()

    for s in range(n_cars):
        model += cp.sum([assign[g, s] for g in range(n_patterns)]) == 1

    for g in range(n_patterns):
        model += cp.sum([assign[g, s] for s in range(n_cars)]) == pattern_demand[g]

    for o in range(n_options):
        width = per_slots[o]
        for start in range(n_cars - width + 1):
            model += cp.sum(
                [
                    assign[g, s]
                    for g in range(n_patterns)
                    if patterns[g][o]
                    for s in range(start, start + width)
                ]
            ) <= at_most[o]

    def extractor():
        values = assign.value()
        remaining = [demand[t] for t in range(n_types)]
        sequence = []

        for s in range(n_cars):
            g = next(g for g in range(n_patterns) if values[g][s])
            chosen_type = next(
                t for t in pattern_to_types[patterns[g]]
                if remaining[t] > 0
            )
            sequence.append(chosen_type)
            remaining[chosen_type] -= 1

        return {"sequence": sequence}

    return model, extractor