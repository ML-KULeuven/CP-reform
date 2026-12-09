import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i,j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()
    dist = cp.cpm_array(dist_matrix)

    # Auxiliary variables for pairwise distances
    pair_dist = []
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            # Sum over positions: dist[code[i,k], code[j,k]]
            pos_sum = cp.sum([dist[code[i,k], code[j,k]] for k in range(codeWordLength)])
            d = cp.intvar(0, codeWordLength * maxDist, name=f"d_{i}_{j}")
            model += (d == pos_sum)
            pair_dist.append(d)

    if pair_dist:  # there is at least one pair
        # Single global constraint: the minimum of all pairwise distances must be >= minDist
        model += (cp.Minimum(pair_dist) >= minDist)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor