import numpy as np
import cpmpy as cp


def build_model(data):
    v = data["v"]
    b = data["b"]
    r = data["r"]
    k = data["k"]
    l = data["l"]

    # Choose the orientation that minimises the number of row-pair constraints
    if b < v:
        # Solve the dual: swap v↔b, r↔k
        vp, bp, rp, kp = b, v, k, r
        transpose_back = True
    else:
        vp, bp, rp, kp = v, b, r, k
        transpose_back = False

    # Incidence matrix of the (possibly transposed) problem
    matrix = cp.boolvar(shape=(vp, bp), name="matrix")
    model = cp.Model()

    # Every row adds up to rp
    model += [cp.sum(row) == rp for row in matrix]

    # Every column adds up to kp
    model += [cp.sum(col) == kp for col in matrix.T]

    # Scalar product of each pair of rows equals l
    for i in range(vp):
        for j in range(i + 1, vp):
            model += (cp.sum(matrix[i, :] * matrix[j, :]) == l)

    def extractor():
        sol = matrix.value().tolist()
        if transpose_back:
            # Transpose back to original (v x b) shape
            sol = [[sol[i][j] for i in range(len(sol))]
                   for j in range(len(sol[0]))]
        return {"matrix": sol}

    return model, extractor