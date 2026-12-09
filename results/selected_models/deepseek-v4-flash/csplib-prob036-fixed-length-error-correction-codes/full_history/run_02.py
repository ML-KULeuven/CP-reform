import cpmpy as cp


def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i,j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Distance matrix as CPMpy array
    dist = cp.cpm_array(dist_matrix)

    max_sum = codeWordLength * maxDist
    N = numOfCodeWords
    L = codeWordLength

    # Explicit pairwise distance variables
    pair_dist = {}
    for i in range(N):
        for j in range(i + 1, N):
            pair_dist[(i, j)] = cp.intvar(0, max_sum, name=f"d_{i}_{j}")

    # Link each pair_dist to its definition and impose bounds
    for i in range(N):
        for j in range(i + 1, N):
            expr = cp.sum([dist[code[i, k], code[j, k]] for k in range(L)])
            model += (pair_dist[(i, j)] == expr)
            model += (pair_dist[(i, j)] >= minDist)
            model += (pair_dist[(i, j)] <= max_sum)   # per‑pair upper bound

    # Cumulative prefix constraints (left‑to‑right)
    for i in range(N):
        cum = 0
        for j in range(i + 1, N):
            cum += pair_dist[(i, j)]
            model += (cum >= (j - i) * minDist)

    # Global total lower bound (upper bound omitted – implied by per‑pair bounds)
    total_all = cp.sum([pair_dist[(i, j)] for i in range(N) for j in range(i + 1, N)])
    model += (total_all >= N * (N - 1) // 2 * minDist)

    # Row symmetry breaking: strict consecutive lexicographic order (or non‑strict if minDist == 0)
    cmp = cp.LexLess if minDist > 0 else cp.LexLessEq
    for i in range(N - 1):
        model += cmp(code[i], code[i + 1])

    # Column symmetry breaking: first row non‑decreasing (no auxiliary variables)
    model += cp.Increasing(code[0])

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor