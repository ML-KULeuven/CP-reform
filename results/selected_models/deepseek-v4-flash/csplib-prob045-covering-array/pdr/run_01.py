import cpmpy as cp
import itertools


def build_model(data):
    """
    Build a covering array model using integer encoding and strict ordering
    on the first g^t columns to enforce covering and break column symmetry.
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")
    model = cp.Model()

    # Precompute powers of g
    g_pows = [g ** i for i in range(t)]
    g_pow_t = g ** t

    # All combinations of t rows
    row_combos = list(itertools.combinations(range(k), t))

    for rows in row_combos:
        # Encoded tuple per column
        comb = cp.intvar(0, g_pow_t - 1, shape=b, name=f"comb_{rows}")

        for c in range(b):
            model += (comb[c] == cp.sum(matrix[rows[i], c] * g_pows[i] for i in range(t)))

        # For the first g^t columns, enforce increasing order.
        # Because there are exactly g^t values from a domain of size g^t,
        # this forces the sequence to be [0,1,...,g^t-1], thereby covering
        # every tuple exactly once.
        if b >= g_pow_t:
            for c in range(g_pow_t - 1):
                model += (comb[c] < comb[c + 1])

    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor