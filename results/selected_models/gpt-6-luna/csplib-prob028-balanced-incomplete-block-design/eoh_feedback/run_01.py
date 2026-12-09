import itertools
import cpmpy as cp


def build_model(data):
    v = data["v"]
    b = data["b"]
    r = data["r"]
    k = data["k"]
    l = data["l"]

    # For a valid block size, represent the design as a multiset of
    # k-subsets, with one integer variable per possible block type.
    if 0 <= k <= v:
        block_types = list(itertools.combinations(range(v), k))
        multiplicity = cp.intvar(0, b, shape=len(block_types), name="multiplicity")
        model = cp.Model()

        model += cp.sum(multiplicity) == b

        for i in range(v):
            model += cp.sum([
                multiplicity[t]
                for t, block in enumerate(block_types)
                if i in block
            ]) == r

        for i in range(v):
            for j in range(i + 1, v):
                model += cp.sum([
                    multiplicity[t]
                    for t, block in enumerate(block_types)
                    if i in block and j in block
                ]) == l

        def extractor():
            counts = multiplicity.value().tolist()
            columns = []
            for block, count in zip(block_types, counts):
                columns.extend([block] * int(count))

            matrix = [
                [bool(i in block) for block in columns]
                for i in range(v)
            ]
            return {"matrix": matrix}

        return model, extractor

    # Invalid block sizes cannot be represented by k-subsets. Retain the
    # incidence formulation so its cardinality constraints determine
    # satisfiability as in the baseline.
    matrix = cp.boolvar(shape=(v, b), name="matrix")
    model = cp.Model()

    for i in range(v):
        model += cp.sum(matrix[i, :]) == r
    for j in range(b):
        model += cp.sum(matrix[:, j]) == k
    for i in range(v):
        for j in range(i + 1, v):
            model += cp.sum(matrix[i, :] & matrix[j, :]) == l

    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor