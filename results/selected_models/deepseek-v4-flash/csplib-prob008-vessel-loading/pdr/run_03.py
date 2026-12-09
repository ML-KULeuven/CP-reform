import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Vessel loading with compact (x,y,ori), dimension‑based orientation pruning,
    x‑only symmetry breaking, and redundant area constraint.
    """
    deck_width  = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    widths  = data["width"]
    lengths = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # Decision variables
    x   = cp.intvar(0, deck_width,  shape=n, name="x")
    y   = cp.intvar(0, deck_length, shape=n, name="y")
    ori = cp.boolvar(shape=n, name="ori")   # 0: width along x, 1: length along x

    # Orientation pruning based on dimension limits
    for i in range(n):
        w, l = widths[i], lengths[i]
        # If width cannot fit in x direction, force length along x
        if w > deck_width and l <= deck_length:
            model += (ori[i] == 1)
        # If length cannot fit in x direction, keep width along x
        elif l > deck_width and w <= deck_length:
            model += (ori[i] == 0)
        # No constraint if both fit in both orientations (or both exceed – then unsat, but no explicit check needed)

    # Linear orientation
    eff_width  = [widths[i]*(1 - ori[i]) + lengths[i]*ori[i] for i in range(n)]
    eff_height = [lengths[i]*(1 - ori[i]) + widths[i]*ori[i]  for i in range(n)]

    # Fit inside deck
    for i in range(n):
        model += (x[i] + eff_width[i]  <= deck_width)
        model += (y[i] + eff_height[i] <= deck_length)

    # Separation / non-overlap
    for i, j in all_pairs(range(n)):
        c1, c2 = classes[i], classes[j]
        sep = separation[c1-1][c2-1]

        left_i   = x[i]
        right_i  = x[i] + eff_width[i]
        bottom_i = y[i]
        top_i    = y[i] + eff_height[i]

        left_j   = x[j]
        right_j  = x[j] + eff_width[j]
        bottom_j = y[j]
        top_j    = y[j] + eff_height[j]

        model += (
            (right_i + sep <= left_j) |
            (left_i >= right_j + sep) |
            (top_i + sep <= bottom_j) |
            (bottom_i >= top_j + sep)
        )

    # Redundant area constraint (implied by geometry)
    total_area = sum(widths[i] * lengths[i] for i in range(n))
    deck_area = deck_width * deck_length
    model += (total_area <= deck_area)

    # Symmetry breaking: x‑only ordering for identical containers
    groups = {}
    for i in range(n):
        key = (classes[i], widths[i], lengths[i])
        groups.setdefault(key, []).append(i)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        indices_sorted = sorted(indices)
        x_seq = [x[idx] for idx in indices_sorted]
        model += cp.Increasing(x_seq)

    def extractor():
        left   = [0]*n
        right  = [0]*n
        top    = [0]*n
        bottom = [0]*n
        for i in range(n):
            w = widths[i]; l = lengths[i]
            ew = w if ori[i].value() == 0 else l
            eh = l if ori[i].value() == 0 else w
            left[i]   = x[i].value()
            right[i]  = left[i] + ew
            bottom[i] = y[i].value()
            top[i]    = bottom[i] + eh
        return {
            "left": left,
            "right": right,
            "top": top,
            "bottom": bottom
        }

    return model, extractor