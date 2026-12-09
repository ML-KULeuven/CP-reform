import cpmpy as cp
from itertools import combinations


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

    if nbCharacter > 0 and codeWordLength > 0:
        values = [dist_matrix[a][b]
                  for a in range(nbCharacter)
                  for b in range(nbCharacter)]
        contribution_lb = min(values)
        contribution_ub = max(values)
        relation = [
            (a, b, dist_matrix[a][b])
            for a in range(nbCharacter)
            for b in range(nbCharacter)
        ]

        for i, j in combinations(range(numOfCodeWords), 2):
            contributions = []
            for k in range(codeWordLength):
                contribution = cp.intvar(
                    contribution_lb, contribution_ub,
                    name=f"dist_{i}_{j}_{k}"
                )
                model += cp.Table(
                    [code[i, k], code[j, k], contribution],
                    relation
                )
                contributions.append(contribution)
            model += cp.sum(contributions) >= minDist
    else:
        # With no positions, each pair has distance zero.
        if codeWordLength == 0:
            for _i, _j in combinations(range(numOfCodeWords), 2):
                model += (0 >= minDist)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor