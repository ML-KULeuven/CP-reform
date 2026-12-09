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

    # Precompute all row combinations and all value tuples
    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))
    n_comb = len(row_combinations)
    n_vals = len(value_tuples)

    # Auxiliary Booleans: match[ri][vi][c] == 1 iff column c contains tuple (vi) at rows (ri)
    match = [[[cp.boolvar(name=f"m_{ri}_{vi}_{c}")
               for c in range(b)]
              for vi in range(n_vals)]
             for ri in range(n_comb)]

    # Link each Boolean to the conjunction of t equalities
    for ri, rows in enumerate(row_combinations):
        for vi, vals in enumerate(value_tuples):
            for c in range(b):
                # match[ri][vi][c] is true iff for all i: matrix[rows[i],c] == vals[i]
                model += (match[ri][vi][c] == cp.all([matrix[rows[i], c] == vals[i] for i in range(t)]))

    # Covering constraint: for each (ri,vi), at least one column has a match
    for ri in range(n_comb):
        for vi in range(n_vals):
            model += cp.sum([match[ri][vi][c] for c in range(b)]) >= 1

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor