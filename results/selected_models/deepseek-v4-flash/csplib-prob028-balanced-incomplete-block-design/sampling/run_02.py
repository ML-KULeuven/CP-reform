import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    v = data["v"]
    b = data["b"]
    r = data["r"]
    k = data["k"]
    l = data["l"]

    matrix = cp.boolvar(shape=(v, b), name="matrix")

    model = cp.Model()

    # Row sums: each row contains exactly r ones
    model += [cp.sum(row) == r for row in matrix]

    # Column sums: each column contains exactly k ones
    model += [cp.sum(col) == k for col in matrix.T]

    # Pairwise dot product condition on the smaller dimension
    if v <= b:
        # Enforce on rows (original orientation)
        model += [np.dot(row_i, row_j) == l for row_i, row_j in all_pairs(matrix)]
    else:
        # Enforce on columns (dual orientation) – fewer pairs
        model += [np.dot(col_i, col_j) == l for col_i, col_j in all_pairs(matrix.T)]

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor