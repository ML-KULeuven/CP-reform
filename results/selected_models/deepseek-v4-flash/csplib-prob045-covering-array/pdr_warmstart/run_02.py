import cpmpy as cp
import itertools

def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision variables: matrix[r,c] in [0, g-1]
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))

    for rows in row_combinations:
        for vals in value_tuples:
            # For each column, build a boolean indicating if all t rows match vals
            col_matches = [
                cp.all([matrix[rows[i], c] == vals[i] for i in range(t)])
                for c in range(b)
            ]
            # At least one column must match (sum of booleans >= 1)
            model += cp.sum(col_matches) >= 1

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor