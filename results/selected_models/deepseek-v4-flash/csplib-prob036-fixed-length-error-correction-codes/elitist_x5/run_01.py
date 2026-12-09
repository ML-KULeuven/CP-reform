import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i, j] ∈ [0, nbCharacter-1]
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    # Auxiliary distance variables for each pair and each position
    pair_indices = list(all_pairs(range(numOfCodeWords)))
    num_pairs = len(pair_indices)
    d = cp.intvar(0, maxDist, shape=(num_pairs, codeWordLength), name="d")

    model = cp.Model()

    # ----- Orthogonal symmetry breaking -----
    # Row symmetry: first column non‑decreasing
    for i in range(1, numOfCodeWords):
        model += (code[i - 1, 0] <= code[i, 0])

    # Row 0 is lexicographically ≤ every other row
    for i in range(1, numOfCodeWords):
        model += cp.LexLessEq(code[0], code[i])

    # Column symmetry: first codeword's characters are non‑decreasing
    for j in range(1, codeWordLength):
        model += (code[0, j - 1] <= code[0, j])

    # Build table of allowed triples (char_i, char_j, distance)
    table_rows = [(a, b, int(dist_matrix[a][b]))
                  for a in range(nbCharacter)
                  for b in range(nbCharacter)]

    # Table constraints linking code characters and auxiliary distance variables
    for p_idx, (i, j) in enumerate(pair_indices):
        for k in range(codeWordLength):
            model += cp.Table([code[i, k], code[j, k], d[p_idx, k]], table_rows)

    # Per‑pair minimum distance constraints
    for p_idx in range(num_pairs):
        model += (cp.sum(d[p_idx, :]) >= minDist)

    # Redundant aggregate distance constraint (strengthens linear relaxation)
    model += (cp.sum(d) >= minDist * num_pairs)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor