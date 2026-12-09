import cpmpy as cp


def build_model(data):
    """
    --- Problem description ---
    Construct a set of codewords over a finite alphabet such that the pairwise
    distance between any two codewords is at least a given minimum distance.

    --- JSON solution format ---
    key: "code"
    value: A list of codewords; each codeword is a list of integers (0-based).

    --- Input data format (JSON) ---
    {
        "nbCharacter": int,
        "maxDist": int,
        "codeWordLength": int,
        "numOfCodeWords": int,
        "minDist": int,
        "dist": [[int]]
    }
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    dmin = None
    dmax = None
    for a in range(nbCharacter):
        for b in range(nbCharacter):
            v = int(dist_matrix[a][b])
            dmin = v if dmin is None else min(dmin, v)
            dmax = v if dmax is None else max(dmax, v)

    model = cp.Model()

    pairs = [(i, j) for i in range(numOfCodeWords) for j in range(i + 1, numOfCodeWords)]
    if len(pairs) > 0 and codeWordLength > 0:
        L = codeWordLength
        implied_lb = max(dmin, minDist - (L - 1) * dmax)
        onehot = cp.boolvar(shape=(numOfCodeWords, L, nbCharacter), name="oh")
        for r in range(numOfCodeWords):
            for k in range(L):
                model += (cp.sum(onehot[r, k, :]) == 1)
                model += (code[r, k] == cp.sum([a * onehot[r, k, a] for a in range(nbCharacter)]))
        if dmin == dmax:
            if L * dmin < minDist:
                model += cp.BoolVal(False)
        else:
            d = cp.intvar(dmin, dmax, shape=(len(pairs), L), name="d")
            for p, (i, j) in enumerate(pairs):
                for k in range(L):
                    model += (d[p, k] >= implied_lb)
                    for a in range(nbCharacter):
                        row = [int(dist_matrix[a][b]) for b in range(nbCharacter)]
                        model += (onehot[i, k, a].implies(d[p, k] == cp.sum([row[b] * onehot[j, k, b] for b in range(nbCharacter)])))
                model += (cp.sum(d[p, :]) >= minDist)
    elif len(pairs) > 0:
        if minDist > 0:
            model += cp.BoolVal(False)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor