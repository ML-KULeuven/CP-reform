import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Fixed-length error correction codes model: first codeword fixed to all zeros,
    cp.Minimum on pairwise distances, and full lexicographic row ordering.

    Input data:
        nbCharacter, maxDist, codeWordLength, numOfCodeWords, minDist, dist

    Returns:
        model, extractor
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i, j] ∈ [0, nbCharacter-1]
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Convert distance matrix to CPMpy array
    dist = cp.cpm_array(dist_matrix)

    # Fix the first codeword to all zeros (breaks column and most row symmetries)
    for j in range(codeWordLength):
        model += (code[0][j] == 0)

    # Compute all pairwise distances
    pair_distances = []
    for row1, row2 in all_pairs(code):
        pair_dist = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        pair_distances.append(pair_dist)

    # Main constraint: minimum of all pairwise distances ≥ minDist
    model += (cp.Minimum(pair_distances) >= minDist)

    # Row symmetry: strict lexicographic ordering of all codewords
    model += cp.LexChainLess(code)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor