import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Vessel loading with hierarchical ordering Booleans for non‑overlap/separation.
    """
    # Unpack parameters
    deck_width   = data["deck_width"]
    deck_length  = data["deck_length"]
    n_containers = data["n_containers"]
    width        = data["width"]
    length       = data["length"]
    classes      = data["classes"]
    separation   = data["separation"]

    model = cp.Model()

    # Decision variables: left, right, top, bottom (same as baseline)
    left   = cp.intvar(0, deck_width,  shape=n_containers, name="left")
    right  = cp.intvar(0, deck_width,  shape=n_containers, name="right")
    top    = cp.intvar(0, deck_length, shape=n_containers, name="top")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # Orientation Boolean (0 = width along x, 1 = length along x)
    orient = cp.boolvar(shape=n_containers, name="orient")

    # Shape constraints: linear equations using orientation (best performing)
    for i in range(n_containers):
        w, l = width[i], length[i]
        eff_w = w + (l - w) * orient[i]
        eff_h = l + (w - l) * orient[i]
        model += right[i] - left[i] == eff_w
        model += top[i] - bottom[i] == eff_h

    # Non‑overlap / separation with hierarchical ordering Booleans
    for i, j in all_pairs(range(n_containers)):
        ci = classes[i] - 1
        cj = classes[j] - 1
        sep = separation[ci][cj]

        # Level 1: horizontal or vertical separation
        horiz = cp.boolvar(name=f"horiz_{i}_{j}")
        vert  = cp.boolvar(name=f"vert_{i}_{j}")
        model += horiz + vert >= 1

        # Level 2: specific directions
        left_of   = cp.boolvar(name=f"l_{i}_{j}")
        right_of  = cp.boolvar(name=f"r_{i}_{j}")
        below_of  = cp.boolvar(name=f"b_{i}_{j}")
        above_of  = cp.boolvar(name=f"a_{i}_{j}")

        model += horiz.implies(left_of | right_of)
        model += vert.implies(below_of | above_of)

        # Directional implications to linear inequalities
        model += left_of.implies(right[i] + sep <= left[j])
        model += right_of.implies(left[i] >= right[j] + sep)
        model += below_of.implies(top[i] + sep <= bottom[j])
        model += above_of.implies(bottom[i] >= top[j] + sep)

    # Extractor
    def extractor():
        return {
            "left":   left.value().tolist(),
            "right":  right.value().tolist(),
            "top":    top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor