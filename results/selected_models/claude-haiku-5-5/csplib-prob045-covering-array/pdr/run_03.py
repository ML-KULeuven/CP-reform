import cpmpy as cp
import itertools


def build_model(data):
    """
    Covering array CA(t,k,g) with b columns.
    For every t-subset S of rows and every base-g code v, some column must
    realize code v. For each (S, column) an integer code variable is linked to
    the base-g value of the t entries, and one-hot Boolean indicators are
    reified from that code. Coverage per code is a sum over columns.
    When b >= g^t, the first g^t columns realize every value tuple on the
    first t-subset of rows (sound column-permutation break).
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))
    num_codes = g ** t

    if len(row_combinations) > 0 and b >= num_codes:
        first_rows = row_combinations[0]
        for c, vals in enumerate(value_tuples):
            for i in range(t):
                model += matrix[first_rows[i], c] == vals[i]

    for rows in row_combinations:
        code = cp.intvar(0, num_codes - 1, shape=(b,), name="code")
        ind = cp.boolvar(shape=(b, num_codes), name="ind")
        for c in range(b):
            model += code[c] == sum(matrix[rows[i], c] * (g ** i) for i in range(t))
            for v in range(num_codes):
                model += ind[c, v] == (code[c] == v)
            model += cp.sum([ind[c, v] for v in range(num_codes)]) == 1
        for v in range(num_codes):
            model += cp.sum([ind[c, v] for c in range(b)]) >= 1

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor