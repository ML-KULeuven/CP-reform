import cpmpy as cp
import numpy as np

def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: codewords
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    # Auxiliary variables for pairwise distance contributions
    # D[i1][i2][k] = distance between code[i1][k] and code[i2][k], for i1 < i2
    # We allocate a full 3D array for convenient indexing, but only use i1 < i2.
    D = np.empty((numOfCodeWords, numOfCodeWords, codeWordLength), dtype=object)
    for i1 in range(numOfCodeWords):
        for i2 in range(i1+1, numOfCodeWords):
            for k in range(codeWordLength):
                D[i1, i2, k] = cp.intvar(0, maxDist, name=f"D_{i1}_{i2}_{k}")

    # Build the allowed tuples for the ternary table
    allowed_tuples = []
    for c1 in range(nbCharacter):
        for c2 in range(nbCharacter):
            d = dist_matrix[c1][c2]
            allowed_tuples.append((c1, c2, d))

    model = cp.Model()

    # Table constraints: link code variables to auxiliary distance variables
    for i1 in range(numOfCodeWords):
        for i2 in range(i1+1, numOfCodeWords):
            for k in range(codeWordLength):
                model += cp.Table([code[i1, k], code[i2, k], D[i1, i2, k]], allowed_tuples)

    # Minimum distance constraints via sum of auxiliary variables
    for i1 in range(numOfCodeWords):
        for i2 in range(i1+1, numOfCodeWords):
            pair_dist = cp.sum([D[i1, i2, k] for k in range(codeWordLength)])
            model += (pair_dist >= minDist)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor