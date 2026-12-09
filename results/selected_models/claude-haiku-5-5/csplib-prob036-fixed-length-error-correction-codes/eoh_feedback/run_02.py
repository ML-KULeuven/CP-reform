import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Fixed-length error-correcting code construction.

    Viewpoint: integer character variables channelled to one-hot Booleans by
    reified equalities b[i,k,c] <=> (code[i,k] == c). The one-hot property is
    stated redundantly to strengthen propagation. For each pair (p,q) and
    position k, a guarded linear equality links the chosen character of p to
    the distance row of the matrix:
        b[p,k,c] -> d[pair,k] == sum_e dist[c][e] * b[q,k,e]
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    C = nbCharacter
    L = codeWordLength
    N = numOfCodeWords

    dmat = [[int(dist_matrix[c][e]) for e in range(C)] for c in range(C)]
    dvals = [dmat[c][e] for c in range(C) for e in range(C)]
    dlo, dhi = min(dvals), max(dvals)

    code = cp.intvar(0, C - 1, shape=(N, L), name="code")
    b = cp.boolvar(shape=(N, L, C), name="b")

    model = cp.Model()

    # Reified channel: b[i,k,c] is true exactly when code[i,k] == c.
    for i in range(N):
        for k in range(L):
            for c in range(C):
                model += (b[i, k, c] == (code[i, k] == c))
            # Redundant one-hot constraint, implied by the channel above.
            model += (cp.sum([b[i, k, c] for c in range(C)]) == 1)

    pairs = list(all_pairs(range(N)))
    d = cp.intvar(dlo, dhi, shape=(len(pairs), L), name="d")

    for idx, (p, q) in enumerate(pairs):
        for k in range(L):
            for c in range(C):
                row_q = cp.sum([dmat[c][e] * b[q, k, e] for e in range(C)])
                model += (b[p, k, c]).implies(d[idx, k] == row_q)
        model += (cp.sum([d[idx, k] for k in range(L)]) >= minDist)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor