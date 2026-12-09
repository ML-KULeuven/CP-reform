import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()
    dist = cp.cpm_array(dist_matrix)

    # Row symmetry: row 0 is strictly lexicographically less than every other row
    for i in range(1, numOfCodeWords):
        model += cp.LexLess(code[0], code[i])

    # Column symmetry: first row is non‑decreasing
    for j in range(codeWordLength - 1):
        model += (code[0][j] <= code[0][j + 1])

    # Pairwise minimum distance constraints (unchanged)
    for row1, row2 in all_pairs(code):
        pair_dist = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        model += (pair_dist >= minDist)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor