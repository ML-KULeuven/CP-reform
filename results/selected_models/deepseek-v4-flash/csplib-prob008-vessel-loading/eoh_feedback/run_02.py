import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Vessel loading model with reified pairwise constraints (corrected to at‑least‑one).
    """
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    widths = data["width"]
    lengths = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # Decision variables: bounding box coordinates
    left   = cp.intvar(0, deck_width,  shape=n, name="left")
    right  = cp.intvar(0, deck_width,  shape=n, name="right")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")
    top    = cp.intvar(0, deck_length, shape=n, name="top")

    # Orientation: either original or rotated 90°
    for i in range(n):
        w, l = widths[i], lengths[i]
        model += ((right[i] - left[i] == w) & (top[i] - bottom[i] == l)) | \
                 ((right[i] - left[i] == l) & (top[i] - bottom[i] == w))

    # Non‑overlap and separation constraints using reified booleans (at least one direction)
    for i in range(n):
        for j in range(i + 1, n):
            sep = separation[classes[i] - 1][classes[j] - 1]

            # 4 boolean variables for the 4 directions
            b_left   = cp.boolvar(name=f"l{i}_{j}")
            b_right  = cp.boolvar(name=f"r{i}_{j}")
            b_bottom = cp.boolvar(name=f"b{i}_{j}")
            b_top    = cp.boolvar(name=f"t{i}_{j}")

            # Implications: each boolean forces the corresponding inequality
            model += b_left.implies(right[i] + sep <= left[j])
            model += b_right.implies(left[i] >= right[j] + sep)
            model += b_bottom.implies(top[i] + sep <= bottom[j])
            model += b_top.implies(bottom[i] >= top[j] + sep)

            # At least one direction must hold (semantically equivalent to original OR)
            model += cp.sum([b_left, b_right, b_bottom, b_top]) >= 1

    # No symmetry breaking added – simpler and still correct

    def extractor():
        return {
            "left":   left.value().tolist(),
            "right":  right.value().tolist(),
            "top":    top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor