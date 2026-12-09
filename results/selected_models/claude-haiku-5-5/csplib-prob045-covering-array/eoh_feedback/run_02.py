import cpmpy as cp
import itertools


def build_model(data):
    """
    Covering array CA(t,k,g) with b columns.
    Baseline coverage constraints plus sound symmetry breaking:
    if b >= g^t, the first g^t columns realise every value tuple on rows 0..t-1
    (column permutation and per-row value relabelling are symmetries of the problem).
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))

    # Symmetry breaking: fix the first len(value_tuples) columns on rows 0..t-1
    # to enumerate all value tuples. Valid because columns can be permuted freely
    # and any covering array must contain every tuple on these rows.
    if b >= len(value_tuples):
        for j, vals in enumerate(value_tuples):
            for i in range(t):
                model += (matrix[i, j] == vals[i])

    # Coverage constraints (same semantics as the baseline)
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