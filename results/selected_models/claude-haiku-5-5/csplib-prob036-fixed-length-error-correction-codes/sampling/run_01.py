import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Precompute the full table of (c, e, dist[c][e]) triples
    triples = []
    for c in range(nbCharacter):
        for e in range(nbCharacter):
            triples.append((c, e, int(dist_matrix[c][e])))

    pairs = list(all_pairs(range(numOfCodeWords)))
    dvars = {}
    for (a, b) in pairs:
        row_d = []
        for k in range(codeWordLength):
            d = cp.intvar(0, int(max(max(r) for r in dist_matrix)), name=f"d_{a}_{b}_{k}")
            model += cp.Table([code[a, k], code[b, k], d], triples)
            row_d.append(d)
        model += (cp.sum(row_d) >= minDist)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor