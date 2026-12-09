import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Fixed‑length error‑correcting code model with explicit distance contributions
    enforced by Table constraints on each (char1, char2, contribution) triple.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i][j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Build the Table of allowed (a, b, contribution) triples from the distance matrix
    table = [(a, b, dist_matrix[a][b]) for a in range(nbCharacter) for b in range(nbCharacter)]

    # For each unordered pair of codewords and each position, post a Table constraint
    # and sum the contributions to enforce the minimum distance.
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            # List of contribution variables for this pair across positions
            contrib = [cp.intvar(0, maxDist, name=f"contrib_{i}_{j}_{k}") for k in range(codeWordLength)]
            for k in range(codeWordLength):
                model += cp.Table([code[i, k], code[j, k], contrib[k]], table)
            model += (cp.sum(contrib) >= minDist)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor