import cpmpy as cp
import itertools


def build_model(data):
    """
    Covering array CA(t, k, g) with b columns.

    Each t-subset of rows gives per-column base-g words linked by linear
    equalities; coverage of all g^t words is a GCC per row subset.

    Symmetry breaking (sound):
      - when b >= g^t, the first g^t columns realize the canonical tuples on
        rows 0..t-1 (column permutation symmetry);
      - every row's symbols are relabelled so that column 0 holds value 0
        (per-row value symmetry, which preserves coverage).
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    num_words = g ** t
    weights = [g ** i for i in range(t)]
    values = list(range(num_words))
    tuples = list(itertools.product(range(g), repeat=t))

    if b >= num_words:
        for j, vals in enumerate(tuples):
            for i in range(t):
                model += matrix[i, j] == vals[i]

    # Per-row value relabelling: column 0 entry of every row is 0
    for r in range(k):
        model += matrix[r, 0] == 0

    for rows in itertools.combinations(range(k), t):
        codes = cp.intvar(0, num_words - 1, shape=b, name=None)
        for c in range(b):
            model += codes[c] == cp.sum([weights[i] * matrix[rows[i], c] for i in range(t)])
        occ = cp.intvar(1, b, shape=num_words, name=None)
        model += cp.GlobalCardinalityCount(list(codes), values, occ)

    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor