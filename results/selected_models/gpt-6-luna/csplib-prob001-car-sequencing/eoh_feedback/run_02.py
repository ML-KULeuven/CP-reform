import cpmpy as cp


def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_types = len(demand)
    n_options = len(at_most)

    # Group types with identical option requirements.
    profile_to_types = {}
    for t in range(n_types):
        profile = tuple(requires[t])
        profile_to_types.setdefault(profile, []).append(t)

    profiles = list(profile_to_types.keys())
    members = [profile_to_types[p] for p in profiles]
    class_demand = [sum(demand[t] for t in ts) for ts in members]
    n_classes = len(profiles)

    # place[c, s] is true iff requirement-profile class c occupies slot s.
    place = cp.boolvar(shape=(n_classes, n_cars), name="place")
    model = cp.Model()

    # Every slot has exactly one profile class.
    for s in range(n_cars):
        model += cp.sum([place[c, s] for c in range(n_classes)]) == 1

    # Enforce total demand for each profile class.
    for c in range(n_classes):
        model += cp.sum([place[c, s] for s in range(n_cars)]) == class_demand[c]

    # Capacity bounds for every option and every applicable window.
    for o in range(n_options):
        requiring_classes = [
            c for c, profile in enumerate(profiles) if profile[o] == 1
        ]
        for start in range(n_cars - per_slots[o] + 1):
            model += cp.sum(
                [
                    place[c, s]
                    for c in requiring_classes
                    for s in range(start, start + per_slots[o])
                ]
            ) <= at_most[o]

    def extractor():
        values = place.value()
        sequence = [None] * n_cars

        # Expand each profile-class position into the original type labels.
        for c, types_in_class in enumerate(members):
            positions = [
                s for s in range(n_cars)
                if values[c][s]
            ]
            offset = 0
            for t in types_in_class:
                count = demand[t]
                for s in positions[offset:offset + count]:
                    sequence[s] = t
                offset += count

        return {"sequence": sequence}

    return model, extractor