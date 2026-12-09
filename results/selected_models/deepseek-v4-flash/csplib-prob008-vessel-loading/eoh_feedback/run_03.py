import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    # 1. Unpack data
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # 2. Position variables
    left = cp.intvar(0, deck_width, shape=n, name="left")
    right = cp.intvar(0, deck_width, shape=n, name="right")
    top = cp.intvar(0, deck_length, shape=n, name="top")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")

    # 3. Orientation variables and constraints
    rot = cp.boolvar(shape=n, name="rot")
    for i in range(n):
        w, l = width[i], length[i]
        # If rot[i] == 1: non‑rotated (width = right-left, length = top-bottom)
        model += (rot[i]).implies(
            (right[i] - left[i] == w) & (top[i] - bottom[i] == l)
        )
        # If rot[i] == 0: rotated (width becomes length, and vice versa)
        model += (~rot[i]).implies(
            (right[i] - left[i] == l) & (top[i] - bottom[i] == w)
        )

    # 4. Non‑overlap with separation – explicit indicator variables
    for i, j in all_pairs(range(n)):
        c1, c2 = classes[i] - 1, classes[j] - 1
        sep = separation[c1][c2]   # symmetrical matrix, works for (i,j) and (j,i)

        # Four Boolean variables for this pair
        b_left    = cp.boolvar()   # i is left of j with separation
        b_right   = cp.boolvar()   # i is right of j with separation
        b_below   = cp.boolvar()   # i is below j with separation
        b_above   = cp.boolvar()   # i is above j with separation

        # Implications
        model += b_left.implies(right[i] + sep <= left[j])
        model += b_right.implies(left[i] >= right[j] + sep)
        model += b_below.implies(top[i] + sep <= bottom[j])
        model += b_above.implies(bottom[i] >= top[j] + sep)

        # At least one separation direction must hold
        model += (b_left + b_right + b_below + b_above) >= 1

    # 5. Extractor (same format as baseline)
    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor