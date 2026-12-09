import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Build a fixed-length error correction codes model with table constraints.
    Semantically equivalent to the baseline but with improved propagation.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]  # list of lists, non‑negative integers

    # Decision variables: code[i, j] is the character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    # Pre‑compute the table of allowed (a, b, dist[a][b]) triples
    table = [(a, b, dist_matrix[a][b]) for a in range(nbCharacter) for b in range(nbCharacter)]

    # Bounds for auxiliary distance variables
    min_dist_val = min(min(row) for row in dist_matrix)
    max_dist_val = max(max(row) for row in dist_matrix)

    model = cp.Model()

    # Create auxiliary distance variables and table constraints
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):  # all unordered pairs
            d_ijk_vars = []  # list of auxiliary variables for this pair
            for k in range(codeWordLength):
                d_ijk = cp.intvar(min_dist_val, max_dist_val, name=f"d_{i}_{j}_{k}")
                d_ijk_vars.append(d_ijk)
                # Table constraint: (code[i,k], code[j,k], d_ijk) must be a row of the table
                model += cp.Table([code[i, k], code[j, k], d_ijk], table)
            # Sum of distances for this pair must be at least minDist
            model += cp.sum(d_ijk_vars) >= minDist

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor