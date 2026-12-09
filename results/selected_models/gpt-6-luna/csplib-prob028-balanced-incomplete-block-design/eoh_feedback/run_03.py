import cpmpy as cp
from itertools import combinations


def build_model(data):
    v = data["v"]
    b = data["b"]
    r = data["r"]
    k = data["k"]
    l = data["l"]

    model = cp.Model()

    # A variable gives the number of times each possible block is used.
    blocks = list(combinations(range(v), k)) if 0 <= k <= v else []
    if not (0 <= k <= v):
        model += False

    multiplicity = cp.intvar(0, b, shape=len(blocks), name="block_count")

    model += cp.sum(multiplicity) == b

    for obj in range(v):
        model += cp.sum(
            [multiplicity[t] for t, block in enumerate(blocks) if obj in block]
        ) == r

    for obj1 in range(v):
        for obj2 in range(obj1 + 1, v):
            model += cp.sum(
                [
                    multiplicity[t]
                    for t, block in enumerate(blocks)
                    if obj1 in block and obj2 in block
                ]
            ) == l

    def extractor():
        matrix = [[False for _ in range(b)] for _ in range(v)]
        col = 0
        for t, block in enumerate(blocks):
            count = multiplicity[t].value()
            for _ in range(count):
                for obj in block:
                    matrix[obj][col] = True
                col += 1
        return {"matrix": matrix}

    return model, extractor