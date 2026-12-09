import cpmpy as cp


def build_model(data):
    """
    Fixed-length error-correction code construction.
    Same input/output contract as the baseline.
    Decision variables are only the one-hot Booleans; symbols are expressions.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    dist_vals = [[int(dist_matrix[a][b]) for b in range(nbCharacter)]
                 for a in range(nbCharacter)]
    dmax = max(max(r) for r in dist_vals)
    row_min = [min(dist_vals[a]) for a in range(nbCharacter)]
    M_row = [dmax - row_min[a] for a in range(nbCharacter)]

    # onehot[i][k][a] <=> codeword i has character a at position k
    onehot = [[[cp.boolvar(name=f"x_{i}_{k}_{a}") for a in range(nbCharacter)]
               for k in range(codeWordLength)]
              for i in range(numOfCodeWords)]

    model = cp.Model()

    # Exactly one character per position
    for i in range(numOfCodeWords):
        for k in range(codeWordLength):
            model += (cp.sum(onehot[i][k]) == 1)

    # Symbol expression: code[i][k] = sum_a a * onehot[i][k][a]
    sym = [[cp.sum([a * onehot[i][k][a] for a in range(nbCharacter)])
            for k in range(codeWordLength)]
           for i in range(numOfCodeWords)]

    # Shared distance-row expressions R[j][k][a] = sum_b dist[a][b] * onehot[j][k][b]
    R = [[[cp.sum([dist_vals[a][b] * onehot[j][k][b] for b in range(nbCharacter)])
           for a in range(nbCharacter)]
          for k in range(codeWordLength)]
         for j in range(numOfCodeWords)]

    # Pairwise minimum distance via linear big-M upper bounds on per-position distances
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            d = cp.intvar(0, dmax, shape=(codeWordLength,), name=f"d_{i}_{j}")
            for k in range(codeWordLength):
                xi = onehot[i][k]
                for a in range(nbCharacter):
                    model += (d[k] <= R[j][k][a] + M_row[a] * (1 - xi[a]))
            model += (cp.sum(d) >= minDist)

    def extractor():
        code_out = []
        for i in range(numOfCodeWords):
            word = []
            for k in range(codeWordLength):
                val = 0
                for a in range(nbCharacter):
                    if int(onehot[i][k][a].value()) == 1:
                        val = a
                        break
                word.append(int(val))
            code_out.append(word)
        return {"code": code_out}

    return model, extractor