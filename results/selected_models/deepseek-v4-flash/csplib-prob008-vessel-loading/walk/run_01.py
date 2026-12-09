import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    W = int(data["deck_width"])
    L = int(data["deck_length"])
    n = int(data["n_containers"])
    widths = [int(w) for w in data["width"]]
    lengths = [int(l) for l in data["length"]]
    classes = [int(c) for c in data["classes"]]
    separation = [[int(s) for s in row] for row in data["separation"]]

    model = cp.Model()

    # Position variables (lower‑left corner)
    x = cp.intvar(0, W, shape=n, name="x")
    y = cp.intvar(0, L, shape=n, name="y")

    # Dimension variables (width along deck, height along deck)
    w = cp.intvar(0, W, shape=n, name="w")
    h = cp.intvar(0, L, shape=n, name="h")

    # Orientation: 0 = normal, 1 = rotated 90°
    rot = cp.boolvar(shape=n, name="rot")

    for i in range(n):
        wid = widths[i]
        leni = lengths[i]

        # Linear encoding of orientation choice
        model += w[i] == wid + rot[i] * (leni - wid)
        model += h[i] == leni + rot[i] * (wid - leni)

        # Fix orientation for square containers
        if wid == leni:
            model += rot[i] == 0

        # Container must stay within deck
        model += x[i] + w[i] <= W
        model += y[i] + h[i] <= L

    # Separation constraints using explicit boolean variables
    for i, j in all_pairs(range(n)):
        sep = separation[classes[i]-1][classes[j]-1]

        # Four relative‑position booleans
        b_left   = cp.boolvar(name=f"left_{i}_{j}")
        b_right  = cp.boolvar(name=f"right_{i}_{j}")
        b_below  = cp.boolvar(name=f"below_{i}_{j}")
        b_above  = cp.boolvar(name=f"above_{i}_{j}")

        # Implication to the corresponding inequality
        model += b_left.implies(x[i] + w[i] + sep <= x[j])
        model += b_right.implies(x[j] + w[j] + sep <= x[i])
        model += b_below.implies(y[i] + h[i] + sep <= y[j])
        model += b_above.implies(y[j] + h[j] + sep <= y[i])

        # At least one must hold (otherwise separation is violated)
        model += b_left | b_right | b_below | b_above

    # Extractor
    def extractor():
        xv = x.value()
        yv = y.value()
        wv = w.value()
        hv = h.value()
        return {
            "left":   xv.tolist(),
            "right":  (xv + wv).tolist(),
            "bottom": yv.tolist(),
            "top":    (yv + hv).tolist()
        }

    return model, extractor