import cpmpy as cp
import itertools


def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")
    model = cp.Model()

    n_codes = g ** t
    max_code = n_codes - 1
    canonical_rows = tuple(range(t))
    can_order_canonical = t <= k and b >= n_codes

    for rows in itertools.combinations(range(k), t):
        codes = cp.intvar(0, max_code, shape=b, name="codes")

        for c in range(b):
            model += codes[c] == cp.sum(
                [matrix[rows[i], c] * (g ** i) for i in range(t)]
            )

        if rows == canonical_rows and can_order_canonical:
            for code in range(n_codes):
                model += codes[code] == code
        elif b == n_codes:
            model += cp.AllDifferent(*[codes[c] for c in range(b)])
        else:
            for code in range(n_codes):
                model += cp.any([codes[c] == code for c in range(b)])

    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor