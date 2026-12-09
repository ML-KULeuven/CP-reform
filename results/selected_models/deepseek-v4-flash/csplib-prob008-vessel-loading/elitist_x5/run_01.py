import cpmpy as cp

def build_model(data):
    """
    Build a vessel loading model with explicit orientation and relative-position booleans.
    """
    deck_width  = data["deck_width"]
    deck_length = data["deck_length"]
    n           = data["n_containers"]
    width       = data["width"]
    length      = data["length"]
    classes     = data["classes"]
    separation  = data["separation"]

    model = cp.Model()

    # ----- Decision variables -----
    left   = cp.intvar(0, deck_width,  shape=n, name="left")
    right  = cp.intvar(0, deck_width,  shape=n, name="right")
    top    = cp.intvar(0, deck_length, shape=n, name="top")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")
    # orientation: 0 = width along x, 1 = length along x
    rotate = cp.boolvar(shape=n, name="rotate")

    # ----- Container shapes and fit -----
    for i in range(n):
        wi, li = width[i], length[i]
        # dx = width + (length - width)*rotate
        model += right[i] - left[i] == wi + (li - wi) * rotate[i]
        # dy = length + (width - length)*rotate
        model += top[i] - bottom[i] == li + (wi - li) * rotate[i]

        # Redundant fit constraints (prune early)
        model += (wi + (li - wi) * rotate[i]) <= deck_width
        model += (li + (wi - li) * rotate[i]) <= deck_length

    # ----- Non‑overlap and separation -----
    for i in range(n):
        for j in range(i + 1, n):
            c1, c2 = classes[i], classes[j]
            sep = separation[c1 - 1][c2 - 1]

            # Four relative‑position booleans
            left_of  = cp.boolvar(name=f"left_{i}_{j}")
            right_of = cp.boolvar(name=f"right_{i}_{j}")
            below    = cp.boolvar(name=f"below_{i}_{j}")
            above    = cp.boolvar(name=f"above_{i}_{j}")

            # Implications: if the boolean is true, the corresponding inequality holds
            model += left_of.implies(right[i] + sep <= left[j])
            model += right_of.implies(left[i] >= right[j] + sep)
            model += below.implies(top[i] + sep <= bottom[j])
            model += above.implies(bottom[i] >= top[j] + sep)

            # At least one relative position must be true
            model += left_of + right_of + below + above >= 1

    # ----- Extractor -----
    def extractor():
        return {
            "left":   left.value().tolist(),
            "right":  right.value().tolist(),
            "top":    top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor