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

    distance_values = [
        dist_matrix[a][b]
        for a in range(nbCharacter)
        for b in range(nbCharacter)
    ]
    dist_lb = min(distance_values)
    dist_ub = max(distance_values)

    # Each tuple maps a symbol pair to its exact directed distance.
    distance_table = [
        (a, b, dist_matrix[a][b])
        for a in range(nbCharacter)
        for b in range(nbCharacter)
    ]

    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            position_distances = []
            for k in range(codeWordLength):
                d = cp.intvar(dist_lb, dist_ub, name=f"dist_{i}_{j}_{k}")
                model += cp.Table(
                    [code[i, k], code[j, k], d],
                    distance_table
                )
                position_distances.append(d)

            model += cp.sum(position_distances) >= minDist

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor