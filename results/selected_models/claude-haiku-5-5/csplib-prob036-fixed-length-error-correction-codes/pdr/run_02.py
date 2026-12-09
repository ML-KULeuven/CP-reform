import cpmpy as cp


def build_model(data):
    """
    Same problem and interface as the baseline:
    numOfCodeWords codewords of length codeWordLength over an alphabet of size
    nbCharacter, every pair of codewords with total distance >= minDist.

    Implication encoding per pair and position, skipping implications whose
    target equals the domain maximum (already enforced by the domain bound).
    Lex row ordering breaks codeword permutation symmetry.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    dmin = min(min(row) for row in dist_matrix)
    dmax = max(max(row) for row in dist_matrix)

    model = cp.Model()

    if numOfCodeWords > 1:
        model += cp.LexChainLessEq(code)

    pairs = [(i, j) for i in range(numOfCodeWords) for j in range(i + 1, numOfCodeWords)]
    d = cp.intvar(dmin, dmax, shape=(len(pairs), codeWordLength), name="d")

    for p, (i, j) in enumerate(pairs):
        for k in range(codeWordLength):
            x = code[i, k]
            y = code[j, k]
            for a in range(nbCharacter):
                for b in range(nbCharacter):
                    w = dist_matrix[a][b]
                    if w == dmax:
                        continue
                    model += ((x == a) & (y == b)).implies(d[p, k] == w)

    for p in range(len(pairs)):
        model += (cp.sum([d[p, k] for k in range(codeWordLength)]) >= minDist)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor