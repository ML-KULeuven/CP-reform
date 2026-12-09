import cpmpy as cp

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

    # Fix the first codeword to all zeros (strong symmetry break)
    for k in range(codeWordLength):
        model += (code[0, k] == 0)

    # Ordered first column for the remaining rows (symmetry break)
    for i in range(numOfCodeWords - 1):
        model += (code[i, 0] <= code[i + 1, 0])

    # Pairwise distance constraints (unchanged)
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            pair_dist = cp.sum([dist[code[i, k], code[j, k]] for k in range(codeWordLength)])
            model += (pair_dist >= minDist)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor