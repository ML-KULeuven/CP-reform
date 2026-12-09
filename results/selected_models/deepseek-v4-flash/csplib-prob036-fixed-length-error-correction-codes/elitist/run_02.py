import cpmpy as cp

def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]                      # maximum entry in distance matrix
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # ------------------------------------------------------------
    # Decision variables: code[i,k] = symbol at position k of codeword i
    # ------------------------------------------------------------
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Build the table of allowed (symbol1, symbol2, distance) triples
    distance_table = [
        (a, b, dist_matrix[a][b])
        for a in range(nbCharacter)
        for b in range(nbCharacter)
    ]

    # ------------------------------------------------------------
    # For each pair (i,j) and each position k, auxiliary variable d_ijk
    # ------------------------------------------------------------
    # We store them in a dictionary keyed by (i,j,k) for simplicity
    d_vars = {}
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            for k in range(codeWordLength):
                # variable domain: 0 .. maxDist
                d = cp.intvar(0, maxDist, name=f"d_{i}_{j}_{k}")
                d_vars[(i, j, k)] = d

                # Table constraint: (code[i,k], code[j,k], d) must match a row
                model += cp.Table([code[i, k], code[j, k], d], distance_table)

            # Sum of distances over all positions must be at least minDist
            model += (cp.sum([d_vars[(i, j, k)] for k in range(codeWordLength)]) >= minDist)

    # ------------------------------------------------------------
    # Symmetry breaking: lexicographic ordering of codewords
    # ------------------------------------------------------------
    for i in range(numOfCodeWords - 1):
        model += cp.LexLessEq(code[i], code[i + 1])

    # ------------------------------------------------------------
    # Solution extractor (same format as baseline)
    # ------------------------------------------------------------
    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor