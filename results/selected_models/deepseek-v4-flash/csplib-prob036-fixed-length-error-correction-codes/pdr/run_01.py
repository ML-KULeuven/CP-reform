import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i][j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1,
                     shape=(numOfCodeWords, codeWordLength),
                     name="code")

    model = cp.Model()

    # Distance matrix
    dist = cp.cpm_array(dist_matrix)

    # Pairwise distance constraints (same as baseline)
    for row1, row2 in all_pairs(code):
        pair_dist = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        model += (pair_dist >= minDist)

    # Column symmetry breaking: first codeword’s characters are non‑decreasing
    model += cp.Increasing(code[0])

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor