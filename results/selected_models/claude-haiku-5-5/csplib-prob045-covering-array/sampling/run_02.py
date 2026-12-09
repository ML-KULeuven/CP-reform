import cpmpy as cp
import itertools


def build_model(data):
    """
    Covering array CA(t,k,g) with b columns; see baseline docstring.
    Reformulation: column-symmetry breaking. When b >= g^t and k >= t, the
    first g^t columns are fixed to enumerate all value tuples on the first t rows.
    Covering constraints are unchanged.
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))

    # Column-symmetry breaking: enumerate all t-tuples on rows 0..t-1 in the first g^t columns
    if k >= t and b >= len(value_tuples):
        for j, vals in enumerate(value_tuples):
            for i in range(t):
                model += (matrix[i, j] == vals[i])

    # Covering constraints (same as baseline)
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