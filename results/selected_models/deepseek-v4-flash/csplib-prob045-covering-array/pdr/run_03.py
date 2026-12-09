import cpmpy as cp
import itertools

def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision variables: covering array matrix
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    row_combinations = list(itertools.combinations(range(k), t))
    g_pow = [g ** i for i in range(t)]          # base-g digit weights (LSB first)
    g_pow_t = g ** t

    first_rows = tuple(range(t))                 # rows 0..t-1 for symmetry break

    for idx, rows in enumerate(row_combinations):
        # Auxiliary integer variables: tuple value of each column for this row combination
        Z = cp.intvar(0, g_pow_t - 1, shape=(b,), name=f"Z_{rows}")

        for c in range(b):
            model += (Z[c] == cp.sum([matrix[rows[i], c] * g_pow[i] for i in range(t)]))

        if idx == 0 and b >= g_pow_t:
            # Symmetry breaking: first g^t columns must have all distinct tuples 0..g^t-1
            for c in range(g_pow_t):
                model += (Z[c] == c)
            # Covering is automatically satisfied for this combination
        else:
            # One global cardinality constraint per remaining combination
            occ = cp.intvar(1, b, shape=(g_pow_t,), name=f"occ_{rows}")
            model += cp.GlobalCardinalityCount(Z, list(range(g_pow_t)), occ)

    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor