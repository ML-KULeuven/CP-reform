import cpmpy as cp
import itertools


def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")
    model = cp.Model()

    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))

    # Choose and fix one witness column for each tuple on the first t rows.
    # These columns can always be selected and reordered in any valid solution.
    if 0 < t <= k:
        for c, vals in enumerate(value_tuples):
            for i in range(t):
                model += matrix[i, c] == vals[i]

    for rows in row_combinations:
        for vals in value_tuples:
            matches = []
            for c in range(b):
                match = cp.boolvar(name=f"match_{rows}_{vals}_{c}")
                model += match == cp.all(
                    [matrix[rows[i], c] == vals[i] for i in range(t)]
                )
                matches.append(match)
            model += cp.sum(matches) >= 1

    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor