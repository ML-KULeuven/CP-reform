import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    min_w = min(min(width), min(length))
    min_wl = [min(width[i], length[i]) for i in range(n)]
    max_w = [max(width[i], length[i]) for i in range(n)]

    left = cp.intvar(0, deck_width, shape=n, name="left")
    right = cp.intvar(0, deck_width, shape=n, name="right")
    top = cp.intvar(0, deck_length, shape=n, name="top")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")

    # Orientation switch: rot[i] = 1 means width along x-axis is length[i]
    rot = cp.boolvar(shape=n, name="rot")

    for i in range(n):
        w, l = width[i], length[i]
        # Horizontal extent: w if not rotated, l if rotated
        model += right[i] - left[i] == w + (l - w) * rot[i]
        # Vertical extent: l if not rotated, w if rotated
        model += top[i] - bottom[i] == l + (w - l) * rot[i]
        # Domain tightening implied by shape and deck bounds
        model += left[i] <= deck_width - min_wl[i]
        model += right[i] >= min_wl[i]
        model += bottom[i] <= deck_length - min_wl[i]
        model += top[i] >= min_wl[i]

    # Pairwise non-overlap with explicit selector booleans
    for x, y in all_pairs(range(n)):
        c1, c2 = classes[x], classes[y]
        sep = separation[c1 - 1][c2 - 1]
        b = cp.boolvar(shape=4)
        model += b[0].implies(right[x] + sep <= left[y])
        model += b[1].implies(left[x] >= right[y] + sep)
        model += b[2].implies(top[x] + sep <= bottom[y])
        model += b[3].implies(bottom[x] >= top[y] + sep)
        model += cp.sum(b) >= 1

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor