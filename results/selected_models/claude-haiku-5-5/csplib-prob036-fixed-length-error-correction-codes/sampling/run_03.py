import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Same problem and JSON contract as the baseline.
    Reformulation: per (codeword pair, position) distance variables linked by
    a Table constraint over the (char1, char2, dist) triples, and a linear
    sum per pair.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    # Triples (a, b, dist[a][b]) for all character pairs
    table = []
    d_min = None
    d_max = None
    for a in range(nbCharacter):
        for b in range(nbCharacter):
            v = int(dist_matrix[a][b])
            table.append([a, b, v])
            if d_min is None or v < d_min:
                d_min = v
            if d_max is None or v > d_max:
                d_max = v

    model = cp.Model()

    pairs = list(all_pairs(range(numOfCodeWords)))
    d = cp.intvar(d_min, d_max, shape=(len(pairs), codeWordLength), name="d")

    for p, (i, j) in enumerate(pairs):
        for k in range(codeWordLength):
            model += cp.Table([code[i, k], code[j, k], d[p, k]], table)
        model += (cp.sum([d[p, k] for k in range(codeWordLength)]) >= minDist)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor