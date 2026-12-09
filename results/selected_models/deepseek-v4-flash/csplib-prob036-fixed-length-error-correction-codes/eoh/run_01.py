import cpmpy as cp


def build_model(data):
    """
    Construct a set of codewords over a finite alphabet such that the pairwise
    distance between any two codewords is at least a given minimum distance.
    Uses explicit implications for the distance look-up instead of table constraints,
    and lexicographic row ordering for symmetry breaking.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: code[i][j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # For every unordered pair of codewords and each position,
    # create a distance variable and replace the table constraint with implications.
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            pair_dist_vars = []
            for k in range(codeWordLength):
                d_ijk = cp.intvar(0, maxDist, name=f"d_{i}_{j}_{k}")
                # Instead of a table constraint, use layer of implications:
                # For each possible character pair (c1,c2), enforce the distance.
                for c1 in range(nbCharacter):
                    for c2 in range(nbCharacter):
                        # (code[i][k]==c1) & (code[j][k]==c2) -> d_ijk == dist_matrix[c1][c2]
                        model += ((code[i][k] == c1) & (code[j][k] == c2)).implies(
                            d_ijk == dist_matrix[c1][c2]
                        )
                pair_dist_vars.append(d_ijk)

            # Sum of per-position distances must be at least minDist
            model += (cp.sum(pair_dist_vars) >= minDist)

    # Symmetry breaking: rows in lexicographic non‑decreasing order
    for i in range(numOfCodeWords - 1):
        model += cp.LexLessEq(code[i], code[i + 1])

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor