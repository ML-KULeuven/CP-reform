import cpmpy as cp
import itertools


def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision Variables
    # matrix[r,c] = value in row r, column c
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))

    # Symmetry breaking (valid whenever a covering array can exist, i.e. b >= g^t):
    # columns can be permuted and each row's values relabelled independently,
    # so the first g^t columns can be fixed to enumerate all t-tuples of rows 0..t-1.
    n_codes = g ** t
    if b >= n_codes and t <= k:
        for c in range(n_codes):
            for i in range(t):
                model += (matrix[i, c] == ((c // (g ** i)) % g))

    for rows in row_combinations:
        for vals in value_tuples:
            # exists a column where all row-values match vals
            col_matches = []
            for c in range(b):
                # AND across the t row constraints, for this column c
                col_matches.append(cp.all([matrix[rows[i], c] == vals[i] for i in range(t)]))
            model += cp.any(col_matches)  # OR across columns

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor