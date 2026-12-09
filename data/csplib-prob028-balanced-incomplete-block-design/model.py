import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    --- Problem description ---
    Balanced Incomplete Block Design (BIBD) generation is a standard combinatorial problem from design theory, originally
    used in the design of statistical experiments but since finding other applications such as cryptography. It is a
    special case of Block Design, which also includes Latin Square problems.

    A BIBD is defined as an arrangement of v distinct objects into b blocks such that each block contains exactly k distinct objects, each object occurs
    in exactly r different blocks, and every two distinct objects occur together in exactly lambda blocks.
    Another way of defining a BIBD is in terms of its incidence matrix, which is a v by b binary matrix with
    exactly r ones per row, k ones per column, and with a scalar product of lambda between any pair of
    distinct rows. A BIBD is therefore specified by its parameters (v, b, r, k, lambda). An example of a solution
    for (7, 7, 3, 3, 1) is:

    0 1 1 0 0 1 0
    1 0 1 0 1 0 0
    0 0 1 1 0 0 1
    1 1 0 0 0 0 1
    0 0 0 0 1 1 1
    1 0 0 1 0 1 0
    0 1 0 1 1 0 0

    --- JSON solution format ---
    key: "matrix"
    value: A list of lists of 0/1 entries representing the incidence matrix.
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "v": int,
        "b": int,
        "r": int,
        "k": int,
        "l": int
    }

    -----------------------------------------
    Builds the BIBD model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
    """
    v = data["v"]
    b = data["b"]
    r = data["r"]
    k = data["k"]
    l = data["l"]

    matrix = cp.boolvar(shape=(v, b), name="matrix")

    model = cp.Model()

    # Every row adds up to r
    model += [cp.sum(row) == r for row in matrix]
    # Every column adds up to k
    model += [cp.sum(col) == k for col in matrix.T]

    # The scalar product of every pair of columns adds up to l
    model += [np.dot(row_i, row_j) == l for row_i, row_j in all_pairs(matrix)]
    
    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor
