import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Builds a CPMpy model for the vessel loading problem.
    Uses explicit orientation booleans and reified relative-position booleans
    to improve propagation and search.
    """
    # ----- input data -----
    deck_width  = data["deck_width"]
    deck_length = data["deck_length"]
    n           = data["n_containers"]
    widths      = data["width"]
    lengths     = data["length"]
    classes     = data["classes"]
    sep         = data["separation"]

    max_dim = max(deck_width, deck_length)

    model = cp.Model()

    # ----- decision variables -----
    # position origins: left and bottom
    x = cp.intvar(0, deck_width,  shape=n, name="x")
    y = cp.intvar(0, deck_length, shape=n, name="y")
    # orientation: rot[i]==0 -> width along x, 1 -> length along x
    rot = cp.boolvar(shape=n, name="rot")
    # effective dimensions (after rotation)
    w = cp.intvar(0, max_dim, shape=n, name="w")
    h = cp.intvar(0, max_dim, shape=n, name="h")

    # ----- orientation constraints -----
    for i in range(n):
        model += (rot[i] == 0).implies(w[i] == widths[i])
        model += (rot[i] == 0).implies(h[i] == lengths[i])
        model += (rot[i] == 1).implies(w[i] == lengths[i])
        model += (rot[i] == 1).implies(h[i] == widths[i])

    # ----- deck boundary -----
    for i in range(n):
        model += x[i] + w[i] <= deck_width
        model += y[i] + h[i] <= deck_length

    # ----- relative‑position booleans and constraints -----
    for i, j in all_pairs(range(n)):
        s = sep[classes[i]-1][classes[j]-1]

        # create four booleans for this pair
        b_left  = cp.boolvar(name=f"left_{i}_{j}")
        b_right = cp.boolvar(name=f"right_{i}_{j}")
        b_below = cp.boolvar(name=f"below_{i}_{j}")
        b_above = cp.boolvar(name=f"above_{i}_{j}")

        # exactly one relative position must hold
        model += cp.sum([b_left, b_right, b_below, b_above]) == 1

        # implications linking the booleans to the respective inequalities
        model += b_left.implies(  x[i] + w[i] + s <= x[j] )
        model += b_right.implies( x[j] + w[j] + s <= x[i] )
        model += b_below.implies( y[i] + h[i] + s <= y[j] )
        model += b_above.implies( y[j] + h[j] + s <= y[i] )

    # ----- solution extractor (same JSON keys as baseline) -----
    def extractor():
        x_vals = x.value().tolist()
        y_vals = y.value().tolist()
        w_vals = w.value().tolist()
        h_vals = h.value().tolist()
        return {
            "left":   x_vals,
            "right":  [x_vals[i] + w_vals[i] for i in range(n)],
            "bottom": y_vals,
            "top":    [y_vals[i] + h_vals[i] for i in range(n)],
        }

    return model, extractor