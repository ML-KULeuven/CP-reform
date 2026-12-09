import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    widths = data["width"]
    lengths = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    # Position variables (identical to baseline)
    left   = cp.intvar(0, deck_width,  shape=n, name="left")
    right  = cp.intvar(0, deck_width,  shape=n, name="right")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")
    top    = cp.intvar(0, deck_length, shape=n, name="top")

    model = cp.Model()

    # ---- Container orientation (boolean + implications) ----
    rot = cp.boolvar(shape=n, name="rot")
    for i in range(n):
        model += (rot[i] == 0).implies(
            (right[i] - left[i] == widths[i]) &
            (top[i] - bottom[i] == lengths[i])
        )
        model += (rot[i] == 1).implies(
            (right[i] - left[i] == lengths[i]) &
            (top[i] - bottom[i] == widths[i])
        )

    # ---- Pairwise separation (four booleans + sum ≥ 1) ----
    for i, j in all_pairs(range(n)):
        ci, cj = classes[i] - 1, classes[j] - 1
        d = separation[ci][cj]

        # Four boolean variables for the four directions
        d0 = cp.boolvar(name=f"sep_{i}_{j}_0")
        d1 = cp.boolvar(name=f"sep_{i}_{j}_1")
        d2 = cp.boolvar(name=f"sep_{i}_{j}_2")
        d3 = cp.boolvar(name=f"sep_{i}_{j}_3")

        # At least one direction must be active
        model += cp.sum([d0, d1, d2, d3]) >= 1

        # Implication from each boolean to its inequality
        model += d0.implies(right[i] + d <= left[j])   # x at least d left of y
        model += d1.implies(left[i] >= right[j] + d)   # x at least d right of y
        model += d2.implies(top[i] + d <= bottom[j])   # x at least d under y
        model += d3.implies(bottom[i] >= top[j] + d)   # x at least d above y

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist()
        }

    return model, extractor