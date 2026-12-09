import cpmpy as cp
import itertools


def build_model(data):
    """
    Covering array of strength t, k rows, g levels, b columns.
    Row-wise relabeling fixes matrix[r,0]=0. Equality literals matrix[r,c]==val are
    created once as shared Boolean views and reused across all t-subsets and value
    tuples; each nonzero tuple's cover is a disjunction over columns 1..b-1.
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    for r in range(k):
        model += (matrix[r, 0] == 0)

    # shared Boolean views eq[r][c][v] == (matrix[r,c] == v)
    eq = [[[matrix[r, c] == v for v in range(g)] for c in range(b)] for r in range(k)]

    value_tuples = [v for v in itertools.product(range(g), repeat=t) if any(v)]

    for rows in itertools.combinations(range(k), t):
        for vals in value_tuples:
            col_matches = []
            for c in range(1, b):
                col_matches.append(cp.all([eq[rows[i]][c][vals[i]] for i in range(t)]))
            model += cp.any(col_matches)

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor