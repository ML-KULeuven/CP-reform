import cpmpy as cp
import numpy as np

def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_types = len(demand)
    n_options = len(at_most)

    # --- Aggregate types with identical requires rows into classes ---
    class_map = {}   # tuple(requires[t]) -> class index
    class_requires = []   # list of lists: requires for each class
    class_demand = []     # int: total demand for each class
    class_members = []    # list of lists: original type indices in each class
    type_to_class = [-1] * n_types

    for t in range(n_types):
        key = tuple(requires[t])
        if key not in class_map:
            cls = len(class_map)
            class_map[key] = cls
            class_requires.append(list(key))
            class_demand.append(0)
            class_members.append([])
        cls = class_map[key]
        class_demand[cls] += demand[t]
        class_members[cls].append(t)
        type_to_class[t] = cls

    n_classes = len(class_map)

    # --- Decision variables ---
    n_cars = sum(demand)
    # Boolean matrix: x[cls][pos] = 1 iff class cls at position pos
    x = cp.boolvar(shape=(n_classes, n_cars), name="x")

    model = cp.Model()

    # --- Exactly one class per position ---
    for pos in range(n_cars):
        model += (cp.sum([x[cls, pos] for cls in range(n_classes)]) == 1)

    # --- Demand per class ---
    for cls in range(n_classes):
        model += (cp.sum([x[cls, pos] for pos in range(n_cars)]) == class_demand[cls])

    # --- Sliding‑window capacity constraints ---
    # Precompute, for each option, the list of classes that require it
    classes_for_option = [
        [cls for cls in range(n_classes) if class_requires[cls][o] == 1]
        for o in range(n_options)
    ]

    for o in range(n_options):
        W = per_slots[o]
        K = at_most[o]
        relevant = classes_for_option[o]
        if not relevant:
            continue
        for start in range(n_cars - W + 1):
            window_expr = cp.sum([x[cls, pos] for pos in range(start, start + W) for cls in relevant])
            model += (window_expr <= K)

    # --- Extractor: map class sequence back to original type sequence ---
    def extractor():
        xval = x.value()
        # Determine class for each position
        class_seq = [int(np.argmax(xval[:, p])) for p in range(n_cars)]

        # Greedy assignment to original types
        rem_demand = demand[:]   # copy
        orig_seq = []
        for cls in class_seq:
            # Find the first original type of this class with remaining demand
            for t in class_members[cls]:
                if rem_demand[t] > 0:
                    orig_seq.append(t)
                    rem_demand[t] -= 1
                    break
        return {"sequence": orig_seq}

    return model, extractor