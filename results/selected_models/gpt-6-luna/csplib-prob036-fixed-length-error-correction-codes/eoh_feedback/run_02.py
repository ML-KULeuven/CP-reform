import cpmpy as cp


def build_model(data):
    nbCharacter = data["nbCharacter"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    code = cp.intvar(
        0, nbCharacter - 1,
        shape=(numOfCodeWords, codeWordLength),
        name="code"
    )

    model = cp.Model()

    # Each allowed tuple maps an ordered pair of symbols to its
    # distance contribution, exactly as in the baseline.
    allowed = [
        (a, b, dist_matrix[a][b])
        for a in range(nbCharacter)
        for b in range(nbCharacter)
    ]
    dist_lb = min(row[b] for row in dist_matrix for b in range(nbCharacter))
    dist_ub = max(row[b] for row in dist_matrix for b in range(nbCharacter))

    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            contributions = []
            for k in range(codeWordLength):
                contribution = cp.intvar(
                    dist_lb, dist_ub, name=f"dist_{i}_{j}_{k}"
                )
                model += cp.Table(
                    [code[i, k], code[j, k], contribution],
                    allowed
                )
                contributions.append(contribution)

            model += cp.sum(contributions) >= minDist

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor