import cpmpy as cp
import itertools


def build_model(data):
    """
    Build a covering array model of strength t.
    Uses column symmetry breaking: for each subset of t rows, the first g^t columns
    are required to be a permutation of all possible t-tuples.
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    num_codes = g ** t  # number of distinct t‑tuples

    # Decision variable: matrix[r,c] in {0..g-1}
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    # If not enough columns to cover all tuples, the instance is UNSAT.
    if b < num_codes:
        model += (0 == 1)  # trivially false
        def extractor():
            return {"matrix": None}
        return model, extractor

    # Precompute base‑g multipliers for the t positions
    multipliers = [g ** i for i in range(t)]

    # All combinations of t rows
    row_combos = list(itertools.combinations(range(k), t))

    for combo in row_combos:
        # Create a code variable for each column
        codes = [cp.intvar(0, num_codes - 1, name=f"code_{combo}_{c}") for c in range(b)]

        # Link each code to the actual matrix values
        for c in range(b):
            model += codes[c] == cp.sum([matrix[combo[i], c] * multipliers[i] for i in range(t)])

        # Symmetry breaking: the first num_codes columns must be a permutation of all codes
        model += cp.AllDifferent(codes[:num_codes])

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor