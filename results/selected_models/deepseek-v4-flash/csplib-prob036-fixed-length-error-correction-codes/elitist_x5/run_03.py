import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Builds the fixed-length error correction codes model with column symmetry
    breaking on the first codeword.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision Variables
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Distance matrix as CPMpy array
    dist = cp.cpm_array(dist_matrix)

    # Pairwise distance constraints (exactly as baseline)
    for row1, row2 in all_pairs(code):
        pair_dist = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        model += (pair_dist >= minDist)

    # ----- Column symmetry: first codeword is non‑decreasing -----
    for k in range(codeWordLength - 1):
        model += (code[0, k] <= code[0, k + 1])

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor