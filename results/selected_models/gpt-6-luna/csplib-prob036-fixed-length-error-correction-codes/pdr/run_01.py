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

    entries = [
        (a, b, dist_matrix[a][b])
        for a in range(nbCharacter)
        for b in range(nbCharacter)
    ]
    dist_values = [entry[2] for entry in entries]
    dist_lb = min(dist_values)
    dist_ub = max(dist_values)

    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            contributions = []
            for k in range(codeWordLength):
                contribution = cp.intvar(
                    dist_lb, dist_ub,
                    name=f"dist_{i}_{j}_{k}"
                )
                model += cp.Table(
                    [code[i, k], code[j, k], contribution],
                    entries
                )
                contributions.append(contribution)

            model += (cp.sum(contributions) >= minDist)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor