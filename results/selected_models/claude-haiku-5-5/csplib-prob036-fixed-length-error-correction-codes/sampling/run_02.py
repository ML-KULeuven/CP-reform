import cpmpy as cp


def build_model(data):
    """
    Same problem and I/O contract as the baseline.
    Reformulation: per-(pair, position) distance variables linked to the
    codeword characters by a Table constraint built from the distance matrix.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    # Allowed (a, b, dist[a][b]) triples, shared by all pairs/positions
    table = []
    lo, hi = None, None
    for a in range(nbCharacter):
        for b in range(nbCharacter):
            d = int(dist_matrix[a][b])
            table.append((a, b, d))
            lo = d if lo is None or d < lo else lo
            hi = d if hi is None or d > hi else hi
    if lo is None:
        lo, hi = 0, 0

    model = cp.Model()

    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            cells = []
            for k in range(codeWordLength):
                dv = cp.intvar(lo, hi, name=f"dv_{i}_{j}_{k}")
                model += cp.Table([code[i, k], code[j, k], dv], table)
                cells.append(dv)
            model += (cp.sum(cells) >= minDist)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor