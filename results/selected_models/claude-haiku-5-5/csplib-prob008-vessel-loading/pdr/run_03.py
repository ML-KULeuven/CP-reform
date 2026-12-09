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

    # Orientation selector: 0 -> (width along x, length along y), 1 -> rotated
    rot = cp.boolvar(shape=n_containers, name="rot")

    for i in range(n_containers):
        model += right[i] == left[i] + width[i] + (length[i] - width[i]) * rot[i]
        model += top[i] == bottom[i] + length[i] + (width[i] - length[i]) * rot[i]

    # Redundant implied bound: total area fits the deck
    total_area = sum(width[i] * length[i] for i in range(n_containers))
    model += total_area <= deck_width * deck_length

    # Pairwise separation with explicit direction selectors
    for x, y in all_pairs(range(n_containers)):
        c1, c2 = classes[x], classes[y]
        sep = separation[c1 - 1][c2 - 1]
        b = cp.boolvar(shape=4)
        model += cp.sum(b) >= 1
        model += b[0].implies(right[x] + sep <= left[y])
        model += b[1].implies(left[x] >= right[y] + sep)
        model += b[2].implies(top[x] + sep <= bottom[y])
        model += b[3].implies(bottom[x] >= top[y] + sep)

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor