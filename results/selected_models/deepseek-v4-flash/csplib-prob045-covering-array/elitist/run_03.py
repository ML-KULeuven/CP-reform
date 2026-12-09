import cpmpy as cp
import itertools


def build_model(data):
    """
    Build a covering array model using digit encoding and NValue constraints.
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision variables: matrix[r,c] ∈ [0, g-1]
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    weights = [g ** i for i in range(t)]

    # Iterate over all combinations of t rows
    for rows in itertools.combinations(range(k), t):
        # Digit variable for each column in this row combination
        digits = cp.intvar(0, g ** t - 1, shape=b, name=f"digits_{rows}")

        # Link digits to matrix entries
        for c in range(b):
            model += (
                digits[c] == cp.sum([matrix[rows[i], c] * weights[i] for i in range(t)])
            )

        # Enforce that all g^t possible values appear at least once among the digits
        model += cp.NValue(digits) == g ** t

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor