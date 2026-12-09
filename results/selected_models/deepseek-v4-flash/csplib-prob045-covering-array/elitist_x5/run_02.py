import cpmpy as cp
import itertools

def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision variables: matrix of shape (k, b)
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    # Precompute powers of g for base‑g encoding
    w = [g ** i for i in range(t)]

    # Generate row combinations in a stable order
    row_combos = list(itertools.combinations(range(k), t))

    for idx, rows in enumerate(row_combos):
        # Auxiliary code variables for this combination
        codes = cp.intvar(0, g ** t - 1, shape=(b,), name=f"codes_{rows}")

        # Link codes to matrix entries (linear combination)
        for c in range(b):
            model += (codes[c] == cp.sum([matrix[rows[i], c] * w[i] for i in range(t)]))

        if idx == 0:
            # --- First row combination: strong symmetry breaking ---
            m = min(b, g ** t)
            # Fix the first m codes to 0, 1, ..., m-1
            for i in range(m):
                model += (codes[i] == i)

            # If there are extra columns, order them lexicographically by the full column vectors
            if b > m:
                # LexChainLessEq on columns (as rows of the transposed submatrix)
                model += cp.LexChainLessEq(cp.cpm_array(matrix[:, m:].T))

            # If not enough columns, still enforce covering (instance will be UNSAT)
            if b < g ** t:
                for v in range(g ** t):
                    model += cp.any([codes[c] == v for c in range(b)])
        else:
            # --- Other row combinations: OR covering over all columns ---
            for v in range(g ** t):
                model += cp.any([codes[c] == v for c in range(b)])

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor