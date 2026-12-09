import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Builds a CP model for the error-correcting code problem.
    Returns (model, extractor).
    """
    nbCharacter   = data["nbCharacter"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist        = data["minDist"]
    dist_matrix    = data["dist"]

    # ---------- decision variables ----------
    # code[i, j] = symbol at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # ---------- symmetry breaking ----------
    # lexicographic non‑decreasing rows
    for i in range(1, numOfCodeWords):
        model += cp.LexLessEq(code[i-1], code[i])

    # ---------- table for distance ----------
    # all possible triples (a, b, dist[a][b])
    triples = [(a, b, dist_matrix[a][b]) for a in range(nbCharacter) for b in range(nbCharacter)]

    # bounds for auxiliary distance variables
    dmin = min(t[2] for t in triples)
    dmax = max(t[2] for t in triples)

    # ---------- pairwise distance constraints ----------
    for i1 in range(numOfCodeWords):
        for i2 in range(i1 + 1, numOfCodeWords):
            # auxiliary distance variables for each position
            d_aux = cp.intvar(dmin, dmax, shape=codeWordLength, name=f"d_{i1}_{i2}")
            # link each (c1, c2, d) using a table constraint
            for k in range(codeWordLength):
                model += cp.Table([code[i1, k], code[i2, k], d_aux[k]], triples)
            # total distance must be at least minDist
            model += cp.sum(d_aux) >= minDist

    # ---------- solution extractor ----------
    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor