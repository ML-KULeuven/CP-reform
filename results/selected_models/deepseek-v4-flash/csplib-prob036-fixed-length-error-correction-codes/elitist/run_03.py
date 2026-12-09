import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Build a model for the error‑correcting code problem.

    Input data JSON keys:
        nbCharacter (int), maxDist (int, unused), codeWordLength (int),
        numOfCodeWords (int), minDist (int), dist ([[int]])

    Output extractor: {"code": [[int]]}
    """
    nbCharacter = data["nbCharacter"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = np.array(data["dist"], dtype=int)

    # Decision variables: codeword symbols
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    # Build the ternary table: (a, b, distance)
    table = []
    for a in range(nbCharacter):
        for b in range(nbCharacter):
            table.append([a, b, int(dist_matrix[a, b])])

    model = cp.Model()

    # Dictionary to store distance contribution variables for each pair (i<j) and each position k
    d_vars = {}

    # Pairwise distance constraints with table
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            pair_d_vars = []
            for k in range(codeWordLength):
                d_ijk = cp.intvar(0, int(np.max(dist_matrix)), name=f"d_{i}_{j}_{k}")
                d_vars[(i, j, k)] = d_ijk
                pair_d_vars.append(d_ijk)
                # Table constraint linking d_ijk to the two symbols
                model += cp.Table([code[i, k], code[j, k], d_ijk], table)
            # Sum of distances for this pair must be at least minDist
            model += cp.sum(pair_d_vars) >= minDist

    # ---- Implied constraints ----

    # Per‑row implied sums: sum over all pairs involving row i
    for i in range(numOfCodeWords):
        row_d_vars = []
        for j in range(numOfCodeWords):
            if j < i:
                for k in range(codeWordLength):
                    row_d_vars.append(d_vars[(j, i, k)])
            elif j > i:
                for k in range(codeWordLength):
                    row_d_vars.append(d_vars[(i, j, k)])
        model += cp.sum(row_d_vars) >= (numOfCodeWords - 1) * minDist

    # Total sum implied constraint
    all_pair_sums = []
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            all_pair_sums.append(cp.sum([d_vars[(i, j, k)] for k in range(codeWordLength)]))
    num_pairs = numOfCodeWords * (numOfCodeWords - 1) // 2
    model += cp.sum(all_pair_sums) >= num_pairs * minDist

    # ---- Symmetry breaking ----
    model += cp.LexChainLess(code)       # rows strictly increasing lexicographically
    model += cp.LexChainLessEq(code.T)   # columns non‑decreasing

    # ---- Extractor ----
    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor