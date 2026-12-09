import cpmpy as cp
import itertools

def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    max_val = g ** t   # number of distinct t‑tuples

    # Decision variables: matrix[r,c] in {0,...,g-1}
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")
    model = cp.Model()

    # ----- Symmetry breaking: first column all zeros -----
    for r in range(k):
        model += (matrix[r, 0] == 0)

    # ----- Covering constraints -----
    if b < max_val:
        # Not enough columns – problem is unsatisfiable
        model += (1 == 0)
    else:
        row_combos = list(itertools.combinations(range(k), t))
        powers = [g ** i for i in range(t)]            # least significant digit first
        first_rows = tuple(range(t))                   # first combination (0..t-1)

        for rows in row_combos:
            # Integer encoding of the t‑tuple in each column
            combo = cp.intvar(0, max_val - 1, shape=b, name=f"combo_{rows}")
            for c in range(b):
                model += (combo[c] == cp.sum([matrix[rows[i], c] * powers[i] for i in range(t)]))

            if rows == first_rows:
                # Strong symmetry break: fix the first max_val columns to all tuples in order
                for c in range(max_val):
                    model += (combo[c] == c)
            else:
                # For all other row combinations, the first max_val columns must
                # still contain each tuple at least once → AllDifferent.
                model += cp.AllDifferent(combo[0:max_val])

    # ----- Extractor -----
    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor