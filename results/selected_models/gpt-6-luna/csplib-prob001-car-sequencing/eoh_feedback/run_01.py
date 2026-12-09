import cpmpy as cp


def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_types = len(demand)
    n_options = len(at_most)

    # Group types that have identical option requirements.
    signature_to_class = {}
    classes = []
    for t in range(n_types):
        signature = tuple(requires[t])
        if signature not in signature_to_class:
            signature_to_class[signature] = len(classes)
            classes.append({"signature": signature, "types": [], "demand": 0})
        c = signature_to_class[signature]
        classes[c]["types"].append(t)
        classes[c]["demand"] += demand[t]

    n_classes = len(classes)
    class_at = cp.boolvar(shape=(n_cars, n_classes), name="class_at")
    model = cp.Model()

    # Exactly one requirement class at each position.
    for s in range(n_cars):
        model += cp.sum(class_at[s, c] for c in range(n_classes)) == 1

    # Satisfy the combined demand of each signature class.
    for c in range(n_classes):
        model += cp.sum(class_at[s, c] for s in range(n_cars)) == classes[c]["demand"]

    # Enforce each option's capacity in every applicable window.
    for o in range(n_options):
        window = per_slots[o]
        requiring_classes = [
            c for c in range(n_classes) if classes[c]["signature"][o] == 1
        ]
        for start in range(n_cars - window + 1):
            model += cp.sum(
                class_at[s, c]
                for s in range(start, start + window)
                for c in requiring_classes
            ) <= at_most[o]

    def extractor():
        class_values = class_at.value()
        remaining = [list(cls["types"]) for cls in classes]
        counts = [0] * n_types
        sequence = []

        for s in range(n_cars):
            c = next(c for c in range(n_classes) if class_values[s][c])
            # Assign the next original type in this class with remaining demand.
            while remaining[c] and counts[remaining[c][0]] == demand[remaining[c][0]]:
                remaining[c].pop(0)
            t = remaining[c][0]
            sequence.append(t)
            counts[t] += 1

        return {"sequence": sequence}

    return model, extractor