import cpmpy as cp

def build_model(data):
    """
    Builds the vessel loading problem with auxiliary ordering variables
    and orientation booleans for improved propagation.
    """
    # 1. Unpack parameters
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # 2. Decision variables for coordinates
    left   = cp.intvar(0, deck_width,  shape=n, name="left")
    right  = cp.intvar(0, deck_width,  shape=n, name="right")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")
    top    = cp.intvar(0, deck_length, shape=n, name="top")

    # 3. Orientation: 0 = width horizontal, 1 = length horizontal
    orientation = cp.boolvar(shape=n, name="orientation")

    for i in range(n):
        w, l = width[i], length[i]
        # If orientation == 0: (right-left) == w and (top-bottom) == l
        model += (orientation[i] == 0).implies((right[i] - left[i] == w) & (top[i] - bottom[i] == l))
        # If orientation == 1: (right-left) == l and (top-bottom) == w
        model += (orientation[i] == 1).implies((right[i] - left[i] == l) & (top[i] - bottom[i] == w))

    # 4. Pairwise non‑overlap and separation constraints with ordering booleans
    for i in range(n):
        for j in range(i + 1, n):
            sep = separation[classes[i]-1][classes[j]-1]

            # Boolean variables for the four relative positions
            lo = cp.boolvar(name=f"lo_{i}_{j}")  # i left of j
            ro = cp.boolvar(name=f"ro_{i}_{j}")  # j left of i
            bo = cp.boolvar(name=f"bo_{i}_{j}")  # i below j
            to = cp.boolvar(name=f"to_{i}_{j}")  # j below i

            # Implications
            model += lo.implies(right[i] + sep <= left[j])
            model += ro.implies(right[j] + sep <= left[i])
            model += bo.implies(top[i] + sep <= bottom[j])
            model += to.implies(top[j] + sep <= bottom[i])

            # At least one of the four must hold
            model += (lo + ro + bo + to) >= 1

    # 5. Extractor function (returns exactly the same JSON format as baseline)
    def extractor():
        return {
            "left":   left.value().tolist(),
            "right":  right.value().tolist(),
            "top":    top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor