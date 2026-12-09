import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    nbCharacter = data["nbCharacter"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i,j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")
    model = cp.Model()

    # Convert distance matrix to CPMpy array
    dist = cp.cpm_array(dist_matrix)

    # Collect all pairwise distances into a list, then convert to CPMpy array
    pair_distances = []
    for row1, row2 in all_pairs(code):
        d = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        pair_distances.append(d)

    pair_arr = cp.cpm_array(pair_distances)

    # Aggregated global constraint: all pairwise distances ≥ minDist
    model += cp.all(pair_arr >= minDist)

    # Lightweight column symmetry breaking: first row non‑decreasing
    model += cp.Increasing(code[0])

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor