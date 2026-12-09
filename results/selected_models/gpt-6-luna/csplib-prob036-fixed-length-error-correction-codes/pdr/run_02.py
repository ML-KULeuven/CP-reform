import cpmpy as cp


def build_model(data):
    nbCharacter = data["nbCharacter"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    code = cp.intvar(
        0,
        nbCharacter - 1,
        shape=(numOfCodeWords, codeWordLength),
        name="code",
    )
    model = cp.Model()

    dist_lb = min(int(dist_matrix[a][b])
                  for a in range(nbCharacter)
                  for b in range(nbCharacter))
    dist_ub = max(int(dist_matrix[a][b])
                  for a in range(nbCharacter)
                  for b in range(nbCharacter))

    # Shift every distance by its global minimum. The table remains exact,
    # while the auxiliary domain is reduced to the distance range width.
    rows = [
        (a, b, int(dist_matrix[a][b]) - dist_lb)
        for a in range(nbCharacter)
        for b in range(nbCharacter)
    ]
    threshold = minDist - codeWordLength * dist_lb

    if threshold > 0:
        for i in range(numOfCodeWords):
            for j in range(i + 1, numOfCodeWords):
                contributions = []
                for k in range(codeWordLength):
                    contribution = cp.intvar(0, dist_ub - dist_lb)
                    model += cp.Table(
                        [code[i, k], code[j, k], contribution],
                        rows,
                    )
                    contributions.append(contribution)

                model += cp.sum(contributions) >= threshold

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor