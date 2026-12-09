import cpmpy as cp

def build_model(data):
    """
    Builds the fixed-length error correction codes model.

    Args:
        data: dict with keys "nbCharacter", "maxDist", "codeWordLength",
              "numOfCodeWords", "minDist", "dist"

    Returns:
        model (cp.Model), extractor (callable)
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # --- Decision variables ---
    # code[i, j] is the character (0..nbCharacter-1) at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # --- Symmetry breaking: lexicographic ordering of codewords ---
    for i in range(numOfCodeWords - 1):
        model += cp.LexLessEq(code[i], code[i+1])

    # --- Precompute allowed triples for Table constraint ---
    # (a, b, dist[a][b]) for all characters a, b
    table_rows = []
    for a in range(nbCharacter):
        for b in range(nbCharacter):
            table_rows.append((a, b, dist_matrix[a][b]))

    # --- For every pair of codewords and every position ---
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            dist_vars = []
            for k in range(codeWordLength):
                # Auxiliary variable for the distance at position k
                d = cp.intvar(0, maxDist, name=f"d_{i}_{j}_{k}")
                dist_vars.append(d)
                # Table constraint: d == dist_matrix[code[i,k], code[j,k]]
                model += cp.Table([code[i, k], code[j, k], d], table_rows)
            # Sum of distances over positions must be >= minDist
            model += cp.sum(dist_vars) >= minDist

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor