import cpmpy as cp
import itertools


def build_model(data):
    """
    Build the covering array model with linear sum constraints
    and column symmetry breaking by fixing the first column to zeros.
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision variables
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")
    model = cp.Model()

    # Symmetry break: the first column must be all zeros
    # (the tuple (0,...,0) must appear somewhere, can be moved to column 0)
    model += matrix[:, 0] == 0

    # Precompute row combinations and value tuples
    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))

    # Covering constraints using linear sum >= 1
    for rows in row_combinations:
        for vals in value_tuples:
            col_matches = []
            for c in range(b):
                col_matches.append(
                    cp.all([matrix[rows[i], c] == vals[i] for i in range(t)])
                )
            model += cp.sum(col_matches) >= 1

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor