import cpmpy as cp

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_types = len(demand)
    n_options = len(at_most)

    # Group types that have identical effects on all option constraints.
    pattern_to_class = {}
    class_types = []
    type_class = [0] * n_types

    for t in range(n_types):
        pattern = tuple(requires[t][o] for o in range(n_options))
        if pattern not in pattern_to_class:
            pattern_to_class[pattern] = len(class_types)
            class_types.append([])
        c = pattern_to_class[pattern]
        class_types[c].append(t)
        type_class[t] = c

    n_classes = len(class_types)
    class_demand = [
        sum(demand[t] for t in class_types[c])
        for c in range(n_classes)
    ]
    class_patterns = [
        tuple(requires[class_types[c][0]][o] for o in range(n_options))
        for c in range(n_classes)
    ]

    # assign[s, c] indicates that slot s uses requirement pattern c.
    assign = cp.boolvar(shape=(n_cars, n_classes), name="assign")
    model = cp.Model()

    for s in range(n_cars):
        model += cp.sum(assign[s, :]) == 1

    for c in range(n_classes):
        model += cp.sum(assign[:, c]) == class_demand[c]

    for o in range(n_options):
        window_size = per_slots[o]
        requiring_classes = [
            c for c in range(n_classes) if class_patterns[c][o]
        ]
        for start in range(n_cars - window_size + 1):
            model += cp.sum([
                assign[s, c]
                for s in range(start, start + window_size)
                for c in requiring_classes
            ]) <= at_most[o]

    def extractor():
        assigned_classes = [
            next(c for c in range(n_classes) if assign[s, c].value())
            for s in range(n_cars)
        ]
        remaining = list(demand)
        sequence = []
        for c in assigned_classes:
            t = next(t for t in class_types[c] if remaining[t] > 0)
            sequence.append(t)
            remaining[t] -= 1
        return {"sequence": sequence}

    return model, extractor