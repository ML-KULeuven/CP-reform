import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")
    model = cp.Model()
    dist = cp.cpm_array(dist_matrix)

    # Pairwise distance constraints with cumulative prefix bounds
    for row1, row2 in all_pairs(code):
        # Original full‑sum constraint
        total = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        model += (total >= minDist)

        # Cumulative prefix lower bounds (redundant but strengthen propagation)
        for k in range(codeWordLength):
            prefix_sum = cp.sum([dist[row1[p], row2[p]] for p in range(k + 1)])
            max_remaining = (codeWordLength - k - 1) * maxDist
            required = minDist - max_remaining
            if required > 0:
                model += (prefix_sum >= required)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor