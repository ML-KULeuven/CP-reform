import cpmpy as cp
import itertools


def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")
    model = cp.Model()
    num_tuples = g ** t

    for rows in itertools.combinations(range(k), t):
        if b < num_tuples:
            model += (False)
            continue

        signatures = cp.intvar(
            0, num_tuples - 1, shape=b, name="signature"
        )

        for c in range(b):
            model += signatures[c] == cp.sum(
                [matrix[rows[i], c] * (g ** i) for i in range(t)]
            )

        # With exactly num_tuples distinct values in a domain of that size,
        # these signatures cover every possible t-tuple.
        model += cp.AllDifferent(signatures[:num_tuples])

    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor