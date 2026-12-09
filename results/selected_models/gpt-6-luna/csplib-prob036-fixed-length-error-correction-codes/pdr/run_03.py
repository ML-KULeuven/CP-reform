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

    diagonal = [dist_matrix[a][a] for a in range(nbCharacter)]
    diagonal_constant = all(v == diagonal[0] for v in diagonal)

    off_diagonal = [
        dist_matrix[a][b]
        for a in range(nbCharacter)
        for b in range(nbCharacter)
        if a != b
    ]
    off_diagonal_constant = (
        not off_diagonal or all(v == off_diagonal[0] for v in off_diagonal)
    )

    if diagonal_constant and off_diagonal_constant:
        same_distance = diagonal[0]
        different_distance = (
            off_diagonal[0] if off_diagonal else same_distance
        )

        if numOfCodeWords > 0:
            for k in range(codeWordLength):
                model += code[0, k] == 0

            # Canonical symbol labels by order of first occurrence.
            for k in range(codeWordLength):
                for i in range(1, numOfCodeWords):
                    model += code[i, k] <= 1 + cp.max(
                        [code[r, k] for r in range(i)]
                    )

        # Position permutations preserve the distances and canonical labels.
        for k in range(codeWordLength - 1):
            model += cp.LexLessEq(
                [code[i, k] for i in range(numOfCodeWords)],
                [code[i, k + 1] for i in range(numOfCodeWords)],
            )

        delta = different_distance - same_distance
        for i in range(numOfCodeWords):
            for j in range(i + 1, numOfCodeWords):
                if delta == 0:
                    model += codeWordLength * same_distance >= minDist
                else:
                    mismatches = cp.sum([
                        code[i, k] != code[j, k]
                        for k in range(codeWordLength)
                    ])

                    if delta > 0:
                        numerator = (
                            minDist - codeWordLength * same_distance
                        )
                        min_mismatches = -((-numerator) // delta)
                        model += mismatches >= min_mismatches
                    else:
                        numerator = (
                            codeWordLength * same_distance - minDist
                        )
                        model += mismatches <= numerator // (-delta)
    else:
        allowed_rows = [
            (a, b, dist_matrix[a][b])
            for a in range(nbCharacter)
            for b in range(nbCharacter)
        ]
        values = [row[2] for row in allowed_rows]
        dist_lb = min(values)
        dist_ub = max(values)

        for i in range(numOfCodeWords):
            for j in range(i + 1, numOfCodeWords):
                contributions = []
                for k in range(codeWordLength):
                    contribution = cp.intvar(
                        dist_lb,
                        dist_ub,
                        name=f"dist_{i}_{j}_{k}",
                    )
                    model += cp.Table(
                        [code[i, k], code[j, k], contribution],
                        allowed_rows,
                    )
                    contributions.append(contribution)

                model += cp.sum(contributions) >= minDist

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor