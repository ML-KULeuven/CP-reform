import cpmpy as cp
import itertools

def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision Variables
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    # Column and value symmetry breaking: fix first column to all zeros
    model += [matrix[r, 0] == 0 for r in range(k)]

    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))

    for rows in row_combinations:
        for vals in value_tuples:
            col_matches = []
            for c in range(b):
                col_matches.append(cp.all([matrix[rows[i], c] == vals[i] for i in range(t)]))
            model += cp.any(col_matches)

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor