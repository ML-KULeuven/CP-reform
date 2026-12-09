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
        name="code",
    )

    model = cp.Model()

    # Each row maps a symbol pair to its exact distance.
    distance_tuples = [
        (a, b, dist_matrix[a][b])
        for a in range(nbCharacter)
        for b in range(nbCharacter)
    ]

    if codeWordLength > 0:
        distance_values = [row[2] for row in distance_tuples]
        dist_vars = cp.intvar(
            min(distance_values),
            max(distance_values),
            shape=(numOfCodeWords, numOfCodeWords, codeWordLength),
            name="position_distance",
        )
    else:
        dist_vars = None

    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            pair_distances = []
            for k in range(codeWordLength):
                d = dist_vars[i, j, k]
                model += cp.Table(
                    [code[i, k], code[j, k], d],
                    distance_tuples,
                )
                pair_distances.append(d)

            model += cp.sum(pair_distances) >= minDist

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor