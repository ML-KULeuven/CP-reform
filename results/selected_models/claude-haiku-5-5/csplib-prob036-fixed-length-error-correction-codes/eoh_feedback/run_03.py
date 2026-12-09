import cpmpy as cp


def build_model(data):
    """
    Fixed-length error-correcting code construction.
    Same input/output contract as the baseline.

    Encoding: one-hot Boolean selectors x[i,k,a]. For each codeword pair (i,l)
    and position k, the distance term d[p,k] is tied to the selectors by one
    linear implication per symbol a of codeword i:
        x[i,k,a] -> d[p,k] == sum_b dist[a][b] * x[l,k,b]
    Because exactly one x[l,k,b] is true, this is equivalent to the pairwise
    implications on (a,b). Redundant per-symbol bounds on d aid propagation.
    """
    nbCharacter = data["nbCharacter"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    A = int(nbCharacter)
    L = int(codeWordLength)
    N = int(numOfCodeWords)

    dist_int = [[int(dist_matrix[a][b]) for b in range(A)] for a in range(A)]
    d_lo = min(v for row in dist_int for v in row)
    d_hi = max(v for row in dist_int for v in row)
    row_lo = [min(dist_int[a]) for a in range(A)]
    row_hi = [max(dist_int[a]) for a in range(A)]

    # x[i,k,a] is true iff codeword i has symbol a at position k
    x = cp.boolvar(shape=(N, L, A), name="x")

    model = cp.Model()

    for i in range(N):
        for k in range(L):
            model += (cp.sum([x[i, k, a] for a in range(A)]) == 1)

    pairs = [(i, l) for i in range(N) for l in range(i + 1, N)]

    if len(pairs) > 0 and L > 0:
        d = cp.intvar(d_lo, d_hi, shape=(len(pairs), L), name="d")
        for p, (i, l) in enumerate(pairs):
            for k in range(L):
                for a in range(A):
                    # Redundant bounds implied by the exact linear implication
                    model += x[i, k, a].implies((d[p, k] >= row_lo[a]) & (d[p, k] <= row_hi[a]))
                    # Exact linear form: distance row a dotted with selectors of codeword l
                    model += x[i, k, a].implies(
                        d[p, k] == cp.sum([dist_int[a][b] * x[l, k, b] for b in range(A)])
                    )
            model += (cp.sum([d[p, k] for k in range(L)]) >= minDist)

    def extractor():
        xv = x.value()
        code = []
        for i in range(N):
            row = []
            for k in range(L):
                sym = 0
                for a in range(A):
                    if bool(xv[i][k][a]):
                        sym = a
                        break
                row.append(int(sym))
            code.append(row)
        return {
            "code": code
        }

    return model, extractor