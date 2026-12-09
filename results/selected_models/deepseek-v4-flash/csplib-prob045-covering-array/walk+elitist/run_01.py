import cpmpy as cp
import itertools

def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision variables: matrix[r,c] in {0,...,g-1}
    matrix = cp.intvar(0, g-1, shape=(k, b), name="matrix")
    model = cp.Model()

    # ---------- Fix first g^t columns for first t rows ----------
    g_t = g ** t
    # Enumerate all tuples for the first t rows, column by column
    for c in range(g_t):
        # compute digits: tuple for column c (most significant row is row 0)
        tmp = c
        digits = []
        for _ in range(t):
            digits.append(tmp % g)
            tmp //= g
        # digits[0] corresponds to row t-1 (least significant), reverse to get row order
        row_vals = digits[::-1]  # now row_vals[0] is for row 0, etc.
        for r in range(t):
            model += (matrix[r, c] == row_vals[r])

    # ---------- Symmetry breaking ----------
    # Value permutation: first column all zero (for all rows)
    model += [matrix[r, 0] == 0 for r in range(k)]

    # Row symmetry: second column non‑decreasing
    for r in range(k-1):
        model += (matrix[r, 1] <= matrix[r+1, 1])

    # Column symmetry: monotonically increasing tuple indices of the first t rows
    weights = [g ** (t - 1 - i) for i in range(t)]  # most significant row first
    tuple_first = [cp.sum([matrix[i, c] * weights[i] for i in range(t)]) for c in range(b)]
    model += cp.Increasing(tuple_first)

    # ---------- Covering constraints (skip first t rows) ----------
    all_row_combos = list(itertools.combinations(range(k), t))
    first_combo = tuple(range(t))

    for rows in all_row_combos:
        if rows == first_combo:
            continue  # already covered by fixed columns
        rows = list(rows)
        idx_exprs = [
            cp.sum([matrix[r, c] * (g ** (t - 1 - idx)) for idx, r in enumerate(rows)])
            for c in range(b)
        ]
        model += (cp.NValue(idx_exprs) == g_t)

    # ---------- Extractor ----------
    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor