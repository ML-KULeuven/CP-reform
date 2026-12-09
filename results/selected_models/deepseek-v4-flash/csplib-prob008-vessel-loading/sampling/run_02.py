import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Vessel loading model with orientation booleans and explicit pairwise indicators.
    """
    # Unpack parameters
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # Decision variables
    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    right = cp.intvar(0, deck_width, shape=n_containers, name="right")
    top = cp.intvar(0, deck_length, shape=n_containers, name="top")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # Orientation: 0 = original orientation, 1 = rotated 90°
    orientation = cp.boolvar(shape=n_containers, name="orientation")

    # Shape constraints with orientation
    for i in range(n_containers):
        # orientation == 0 => width along X, length along Y
        model += (orientation[i] == 0).implies(
            (right[i] - left[i] == width[i]) & (top[i] - bottom[i] == length[i])
        )
        # orientation == 1 => length along X, width along Y
        model += (orientation[i] == 1).implies(
            (right[i] - left[i] == length[i]) & (top[i] - bottom[i] == width[i])
        )

    # Separation: non‑overlap with minimum distance
    for i, j in all_pairs(range(n_containers)):
        sep = separation[classes[i] - 1][classes[j] - 1]

        # Indicator variables for the four relative positions
        L = cp.boolvar(name=f"L_{i}_{j}")
        R = cp.boolvar(name=f"R_{i}_{j}")
        B = cp.boolvar(name=f"B_{i}_{j}")
        A = cp.boolvar(name=f"A_{i}_{j}")

        # At least one ordering must hold
        model += L + R + B + A >= 1

        # Link indicators to the actual inequalities
        model += L.implies(right[i] + sep <= left[j])
        model += R.implies(left[i] >= right[j] + sep)
        model += B.implies(top[i] + sep <= bottom[j])
        model += A.implies(bottom[i] >= top[j] + sep)

    # Extractor: returns coordinates exactly as baseline
    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor