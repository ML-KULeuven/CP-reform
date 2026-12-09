import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Vessel loading model with explicit boolean decomposition for
    rotation and separation constraints.
    """
    # 1. Unpack parameters
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    # 2. Create model
    model = cp.Model()

    # 3. Decision variables
    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    right = cp.intvar(0, deck_width, shape=n_containers, name="right")
    top = cp.intvar(0, deck_length, shape=n_containers, name="top")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # Rotation indicator (0 = width along x, 1 = length along x)
    rot = cp.boolvar(shape=n_containers, name="rot")

    # Shape constraints using rotation booleans
    for i in range(n_containers):
        # rot[i] == 0  →  width x length
        model += (~rot[i]).implies(right[i] - left[i] == width[i])
        model += (~rot[i]).implies(top[i] - bottom[i] == length[i])
        # rot[i] == 1  →  length x width
        model += rot[i].implies(right[i] - left[i] == length[i])
        model += rot[i].implies(top[i] - bottom[i] == width[i])

    # Separation constraints with auxiliary booleans
    for i, j in all_pairs(range(n_containers)):
        c1, c2 = classes[i], classes[j]
        sep = separation[c1 - 1][c2 - 1]

        # Four relative position booleans
        lof = cp.boolvar()   # i left of j
        rof = cp.boolvar()   # i right of j
        boc = cp.boolvar()   # i below j
        abc = cp.boolvar()   # i above j

        # Implications to inequality constraints
        model += lof.implies(right[i] + sep <= left[j])
        model += rof.implies(left[i] >= right[j] + sep)
        model += boc.implies(top[i] + sep <= bottom[j])
        model += abc.implies(bottom[i] >= top[j] + sep)

        # At least one relation must hold
        model += cp.any([lof, rof, boc, abc])

    # 4. Extractor
    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor