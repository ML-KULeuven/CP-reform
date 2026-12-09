import cpmpy as cp
from itertools import combinations

def build_model(data):
    nbChar = data["nbCharacter"]
    codeLen = data["codeWordLength"]
    nWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist = data["dist"]  # 2D list of ints

    # decision variables: codewords
    code = cp.intvar(0, nbChar - 1, shape=(nWords, codeLen), name="code")

    # auxiliary variables: distance contributed by each pair at each position
    # bounds: min and max of distance matrix
    flat_dist = [dist[a][b] for a in range(nbChar) for b in range(nbChar)]
    d_lb = min(flat_dist)
    d_ub = max(flat_dist)
    # d[i,j,k] with i<j (ordered pairs)
    # we'll store in a dictionary for simplicity, but later use in sums
    d_vars = {}
    for i, j in combinations(range(nWords), 2):
        d_vars[(i,j)] = cp.intvar(d_lb, d_ub, shape=(codeLen,), name=f"d_{i}_{j}")

    model = cp.Model()

    # ---- symmetry breaking ----
    # rows are lexicographically non‑decreasing
    model += cp.LexChainLess(code)
    # first column is non‑decreasing (partial column symmetry)
    model += cp.Increasing(code[:, 0])

    # ---- distance constraints via table ----
    # build allowed tuples: [char_i, char_j, distance]
    allowed = []
    for a in range(nbChar):
        for b in range(nbChar):
            allowed.append([a, b, dist[a][b]])

    for i, j in combinations(range(nWords), 2):
        d_arr = d_vars[(i,j)]  # shape (codeLen,)
        for k in range(codeLen):
            model += cp.Table([code[i,k], code[j,k], d_arr[k]], allowed)

        # pairwise distance sum >= minDist
        model += cp.sum(d_arr) >= minDist

    # ---- redundant global sum ----
    total_pairs = nWords * (nWords - 1) // 2
    all_dist_sum = cp.sum([cp.sum(d_vars[(i,j)]) for i,j in combinations(range(nWords),2)])
    model += all_dist_sum >= total_pairs * minDist

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor