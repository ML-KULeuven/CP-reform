import cpmpy as cp


def build_model(data):
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    n_cars = sum(demand)
    n_types = len(demand)
    n_options = len(at_most)

    # choice[t, s] is true iff position s contains car type t.
    choice = cp.boolvar(shape=(n_types, n_cars), name="choice")
    model = cp.Model()

    # Exactly one type at each position, and exactly the required demand of each type.
    for s in range(n_cars):
        model += cp.sum(choice[:, s]) == 1
    for t in range(n_types):
        model += cp.sum(choice[t, :]) == demand[t]

    # Each option's capacity applies to every window of its specified length.
    for o in range(n_options):
        for s in range(n_cars - per_slots[o] + 1):
            terms = [
                choice[t, p]
                for p in range(s, s + per_slots[o])
                for t in range(n_types)
                if requires[t][o]
            ]
            model += cp.sum(terms) <= at_most[o]

    def extractor():
        values = choice.value()
        return {
            "sequence": [
                next(t for t in range(n_types) if values[t][s])
                for s in range(n_cars)
            ]
        }

    return model, extractor