import cpmpy as cp
import itertools


def build_model(data):
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")
    model = cp.Model()

    if t == 0:
        # The sole empty tuple must occur in at least one column.
        if b == 0:
            model += (0 == 1)

    elif 1 <= t <= k:
        code_count = g ** t

        if b < code_count:
            # Every selected row subset needs one column per tuple.
            model += (0 == 1)
        else:
            anchor_rows = tuple(range(t))

            for rows in itertools.combinations(range(k), t):
                codes = cp.intvar(0, code_count - 1, shape=b, name="code")

                for c in range(b):
                    model += codes[c] == cp.sum([
                        matrix[row, c] * (g ** i)
                        for i, row in enumerate(rows)
                    ])

                if rows == anchor_rows:
                    # Column symmetry break: order one witness for each
                    # anchor tuple into the first code_count columns.
                    for code in range(code_count):
                        model += codes[code] == code
                else:
                    model += cp.NValue(codes) == code_count

    # For t > k there are no t-row subsets, so coverage is vacuous.

    def extractor():
        return {"matrix": matrix.value().tolist()}

    return model, extractor