import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    right = cp.intvar(0, deck_width, shape=n_containers, name="right")
    top = cp.intvar(0, deck_length, shape=n_containers, name="top")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # Orientation: rot[i] = 0 -> (width along x, length along y); rot[i] = 1 -> swapped
    rot = cp.boolvar(shape=n_containers, name="rot")

    for i in range(n_containers):
        model += (right[i] - left[i] == width[i] * (1 - rot[i]) + length[i] * rot[i])
        model += (top[i] - bottom[i] == length[i] * (1 - rot[i]) + width[i] * rot[i])

    # Pairwise separation with explicit selector literals
    for x, y in all_pairs(range(n_containers)):
        c1, c2 = classes[x], classes[y]
        sep = separation[c1 - 1][c2 - 1]
        s = cp.boolvar(shape=4)
        model += s[0].implies(right[x] + sep <= left[y])
        model += s[1].implies(left[x] >= right[y] + sep)
        model += s[2].implies(top[x] + sep <= bottom[y])
        model += s[3].implies(bottom[x] >= top[y] + sep)
        model += cp.sum(s) >= 1

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor