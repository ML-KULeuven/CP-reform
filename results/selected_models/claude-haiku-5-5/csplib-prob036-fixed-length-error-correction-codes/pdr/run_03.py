import cpmpy as cp


def build_model(data):
    """
    Fixed-length error-correcting code construction.
    See baseline docstring for input/output format.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    nb = nbCharacter
    W = codeWordLength
    N = numOfCodeWords

    code = cp.intvar(0, nb - 1, shape=(N, W), name="code")

    model = cp.Model()

    table = []
    for a in range(nb):
        for b in range(nb):
            table.append((a, b, int(dist_matrix[a][b])))

    d_min = min(t[2] for t in table)
    d_max = max(t[2] for t in table)

    for i in range(N):
        for j in range(i + 1, N):
            dvars = []
            for k in range(W):
                d = cp.intvar(d_min, d_max, name=f"d_{i}_{j}_{k}")
                model += cp.Table([code[i, k], code[j, k], d], table)
                dvars.append(d)
            model += (cp.sum(dvars) >= minDist)

    if N > 1:
        model += cp.LexChainLessEq(code)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor