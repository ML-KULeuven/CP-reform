import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Builds the fixed-length error correction codes model with
    instance‑adaptive symmetry breaking.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]          # unused, retained for compatibility
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i, j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Pairwise distance constraints (unchanged from baseline)
    dist = cp.cpm_array(dist_matrix)
    for row1, row2 in all_pairs(code):
        pair_dist = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        model += (pair_dist >= minDist)

    # Adaptive symmetry breaking: only add row ordering when the instance is large enough
    # to benefit (overhead < pruning). Threshold based on number of codewords.
    if numOfCodeWords >= 5:
        if minDist > 0:
            model += cp.LexChainLess(code)
        else:
            model += cp.LexChainLessEq(code)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor