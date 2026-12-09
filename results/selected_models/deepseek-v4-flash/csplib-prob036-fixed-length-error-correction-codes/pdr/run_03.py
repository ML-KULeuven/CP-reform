import cpmpy as cp

def build_model(data):
    nbCharacter   = data["nbCharacter"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist        = data["minDist"]
    dist_matrix    = data["dist"]

    # Decision variables: character at each position of each codeword
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Symmetry breaking: fix first codeword to all zeros (character renaming)
    for k in range(codeWordLength):
        model += (code[0, k] == 0)

    # Symmetry breaking: lexicographically increasing rows (row permutation)
    for i in range(1, numOfCodeWords):
        model += cp.LexLess(code[i - 1], code[i])

    # Distance constraints as in baseline
    dist = cp.cpm_array(dist_matrix)
    for row1, row2 in [(i, j) for i in range(numOfCodeWords) for j in range(i+1, numOfCodeWords)]:
        pair_dist = cp.sum([dist[code[row1, k], code[row2, k]] for k in range(codeWordLength)])
        model += (pair_dist >= minDist)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor