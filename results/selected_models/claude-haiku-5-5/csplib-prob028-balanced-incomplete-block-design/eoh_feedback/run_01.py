import numpy as np
import cpmpy as cp


def build_model(data):
    v = data["v"]
    b = data["b"]
    r = data["r"]
    k = data["k"]
    l = data["l"]

    matrix = cp.boolvar(shape=(v, b), name="matrix")

    model = cp.Model()

    # Every object occurs in exactly r blocks
    model += [cp.sum(row) == r for row in matrix]
    # Every block contains exactly k objects
    model += [cp.sum(col) == k for col in matrix.T]

    # Every pair of distinct objects co-occurs in exactly l blocks
    for i in range(v):
        for j in range(i + 1, v):
            model += [cp.sum(matrix[i] * matrix[j]) == l]

    # Redundant global identities (implied by the constraints above).
    # Checked on the constant parameters: if they fail, the instance is infeasible.
    if v * r != b * k or r * (k - 1) != l * (v - 1):
        model += [cp.BoolVal(False)]

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor