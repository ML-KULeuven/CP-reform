import cpmpy as cp


def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_types = len(demand)
    n_options = len(at_most)

    pattern_to_types = {}
    for t in range(n_types):
        pattern = tuple(requires[t][o] for o in range(n_options))
        pattern_to_types.setdefault(pattern, []).append(t)

    patterns = list(pattern_to_types.keys())
    n_patterns = len(patterns)
    pattern_demand = [
        sum(demand[t] for t in pattern_to_types[pattern])
        for pattern in patterns
    ]

    selected = cp.boolvar(shape=(n_cars, n_patterns), name="selected")
    uses_option = cp.boolvar(shape=(n_cars, n_options), name="uses_option")

    model = cp.Model()

    for s in range(n_cars):
        model += cp.sum(selected[s, :]) == 1

    for p in range(n_patterns):
        model += cp.sum(selected[:, p]) == pattern_demand[p]

    # With exactly one selected pattern per position, option use is
    # the linear sum of selected patterns requiring that option.
    for s in range(n_cars):
        for o in range(n_options):
            requiring_patterns = [
                selected[s, p]
                for p in range(n_patterns)
                if patterns[p][o]
            ]
            model += uses_option[s, o] == cp.sum(requiring_patterns)

    for o in range(n_options):
        window_size = per_slots[o]
        for start in range(n_cars - window_size + 1):
            model += cp.sum(
                uses_option[start:start + window_size, o]
            ) <= at_most[o]

    def extractor():
        pattern_values = selected.value()
        sequence = [None] * n_cars

        for p, pattern in enumerate(patterns):
            positions = [
                s for s in range(n_cars) if pattern_values[s][p]
            ]
            offset = 0
            for t in pattern_to_types[pattern]:
                count = demand[t]
                for s in positions[offset:offset + count]:
                    sequence[s] = t
                offset += count

        return {"sequence": sequence}

    return model, extractor