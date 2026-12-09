import cpmpy as cp


def build_model(data):
    """
    Construct a set of codewords over a finite alphabet such that the pairwise
    distance between any two codewords is at least a given minimum distance.
    
    Uses auxiliary distance variables with Table constraints for strong
    propagation, but without implied cumulative prefix bounds.
    """
    nbCharacter     = data["nbCharacter"]
    maxDist         = data["maxDist"]
    codeWordLength  = data["codeWordLength"]
    numOfCodeWords  = data["numOfCodeWords"]
    minDist         = data["minDist"]
    dist_matrix     = data["dist"]

    # Decision variable: code[i,j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Pre‑compute all possible (a,b,dist[a][b]) tuples for the Table constraint
    distance_table = [(a, b, dist_matrix[a][b])
                      for a in range(nbCharacter) for b in range(nbCharacter)]

    # For each unordered pair of distinct codewords
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            # Auxiliary variables for the distance at each position
            d_vars = []
            for k in range(codeWordLength):
                d_ijk = cp.intvar(0, maxDist, name=f"d_{i}_{j}_{k}")
                d_vars.append(d_ijk)

                # Table constraint: (code[i,k], code[j,k], d_ijk) must be in distance_table
                model += cp.Table([code[i, k], code[j, k], d_ijk], distance_table)

            # Total distance for this pair must be at least minDist
            model += (cp.sum(d_vars) >= minDist)

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor