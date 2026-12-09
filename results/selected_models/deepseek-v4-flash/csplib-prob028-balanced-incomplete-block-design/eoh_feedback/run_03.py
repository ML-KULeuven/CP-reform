import numpy as np
import cpmpy as cp


def build_model(data):
    """
    BIBD model with adaptive complement and Count constraints for both row and column sums.
    """
    v = data["v"]
    b = data["b"]
    r = data["r"]
    k = data["k"]
    l = data["l"]

    # Decide whether to model the complement (if row sum would be smaller)
    model_original = (r <= b - r)  # original row sum (r) <= complement row sum (b-r)

    if model_original:
        row_target = r
        col_target = k
        pair_target = l
    else:
        row_target = b - r
        col_target = v - k
        pair_target = b - 2 * r + l

    # Boolean incidence matrix (M or N depending on adaptive choice)
    matrix = cp.boolvar(shape=(v, b), name="matrix")

    model = cp.Model()

    # Row sums using Count for stronger propagation (as in parent)
    model += [cp.Count(row, 1) == row_target for row in matrix]

    # Column sums using Count for stronger propagation (new change)
    model += [cp.Count(col, 1) == col_target for col in matrix.T]

    # Pairwise row dot products (unchanged)
    for i in range(v - 1):
        for j in range(i + 1, v):
            model += (cp.sum(matrix[i, :] * matrix[j, :]) == pair_target)

    def extractor():
        if model_original:
            return {"matrix": matrix.value().tolist()}
        else:
            # Complement to get original
            mat = 1 - matrix.value()
            return {"matrix": mat.tolist()}

    return model, extractor