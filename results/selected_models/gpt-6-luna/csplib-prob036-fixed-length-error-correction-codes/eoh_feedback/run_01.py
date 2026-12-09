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

    if codeWordLength > 0:
        max_entry = max(
            dist_matrix[a][b]
            for a in range(nbCharacter)
            for b in range(nbCharacter)
        )
        min_entry = min(
            dist_matrix[a][b]
            for a in range(nbCharacter)
            for b in range(nbCharacter)
        )

        per_position_lb = max(
            min_entry,
            minDist - (codeWordLength - 1) * max_entry,
        )

        table_rows = [
            (a, b, dist_matrix[a][b])
            for a in range(nbCharacter)
            for b in range(nbCharacter)
            if dist_matrix[a][b] >= per_position_lb
        ]

        for i in range(numOfCodeWords):
            for j in range(i + 1, numOfCodeWords):
                if not table_rows:
                    model += False
                    continue

                position_distances = []
                for k in range(codeWordLength):
                    d = cp.intvar(
                        per_position_lb,
                        max_entry,
                        name=f"distance_{i}_{j}_{k}",
                    )
                    model += cp.Table(
                        [code[i, k], code[j, k], d],
                        table_rows,
                    )
                    position_distances.append(d)

                model += cp.sum(position_distances) >= minDist

                for t in range(1, codeWordLength):
                    # Prefix bound: the remaining suffix has limited capacity.
                    model += (
                        cp.sum(position_distances[:t])
                        >= minDist - (codeWordLength - t) * max_entry
                    )

                    # Suffix bound: the preceding prefix has limited capacity.
                    model += (
                        cp.sum(position_distances[t:])
                        >= minDist - t * max_entry
                    )
    elif numOfCodeWords >= 2 and minDist > 0:
        model += False

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor