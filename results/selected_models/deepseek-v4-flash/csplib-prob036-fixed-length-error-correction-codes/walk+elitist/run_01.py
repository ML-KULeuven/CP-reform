import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Construct error‑correcting codes with minimum pairwise distance.
    """
    nbCharacter = data["nbCharacter"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i,j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")
    dist = cp.cpm_array(dist_matrix)

    model = cp.Model()

    # Pairwise distance constraints (same as baseline)
    for row1, row2 in all_pairs(code):
        pair_dist = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        model += (pair_dist >= minDist)

    # Strong symmetry break: lexicographic ordering of rows (non‑decreasing)
    for i in range(numOfCodeWords - 1):
        model += cp.LexLessEq(code[i], code[i + 1])

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor