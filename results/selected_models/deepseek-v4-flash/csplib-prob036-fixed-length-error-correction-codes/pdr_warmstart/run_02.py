import cpmpy as cp

def build_model(data):
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")
    model = cp.Model()
    dist = cp.cpm_array(dist_matrix)

    # ---------- Symmetry breaking (best 1.58× backbone) ----------
    # Rows: non‑strict global lexicographic order
    model += cp.LexChainLess(code)
    # Columns: strict loop on adjacent column vectors
    for k in range(codeWordLength - 1):
        model += cp.LexLess(code[:, k], code[:, k + 1])
    # Redundant monotonicity for early propagation
    model += cp.Increasing(code[:, 0])
    model += cp.Increasing(code[0, :])

    # ---------- Distance constraints with redundant prefix bounds ----------
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            # 1) Full distance sum constraint (original)
            full_sum = cp.sum([dist[code[i, p], code[j, p]] for p in range(codeWordLength)])
            model += (full_sum >= minDist)

            # 2) Redundant prefix constraints: at each position k,
            #    the cumulative sum of the first k+1 terms plus
            #    the maximum possible from the remaining positions
            #    must be at least minDist.
            remaining_max = (codeWordLength - 1) * maxDist  # max contribution from all but first position
            for k in range(codeWordLength - 1):
                prefix_sum = cp.sum([dist[code[i, p], code[j, p]] for p in range(k + 1)])
                model += (prefix_sum + remaining_max >= minDist)
                remaining_max -= maxDist  # decrease by maxDist for next iteration

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor