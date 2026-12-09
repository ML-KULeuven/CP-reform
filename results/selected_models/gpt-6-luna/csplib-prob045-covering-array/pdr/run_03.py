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
    n_codes = g ** t

    # Independent relabeling of each row lets its first entry be fixed to 0.
    if b > 0:
        for r in range(k):
            model += matrix[r, 0] == 0

    # Columns are interchangeable. Coverage on the first t rows allows the
    # first n_codes columns to be fixed to the complete tuple enumeration.
    if t > 0 and b >= n_codes:
        for code in range(n_codes):
            for i in range(t):
                model += matrix[i, code] == (
                    (code // (g ** (t - 1 - i))) % g
                )

    if b == 0:
        if row_combinations:
            model += False
    else:
        for rows in row_combinations:
            codes = cp.intvar(0, n_codes - 1, shape=b, name="projection")

            for c in range(b):
                model += codes[c] == sum(
                    matrix[rows[i], c] * (g ** (t - 1 - i))
                    for i in range(t)
                )

            witnesses = cp.intvar(0, b - 1, shape=n_codes, name="witness")
            for value in range(n_codes):
                model += cp.Element(codes, witnesses[value]) == value

    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor