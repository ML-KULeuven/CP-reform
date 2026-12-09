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

    # o[i] = 1: x-extent is width, y-extent is length; o[i] = 0: swapped.
    o = cp.boolvar(shape=n, name="o")

    min_ext = [min(width[i], length[i]) for i in range(n)]

    left = cp.intvar(0, deck_width, shape=n, name="left")
    right = cp.intvar(0, deck_width, shape=n, name="right")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")
    top = cp.intvar(0, deck_length, shape=n, name="top")

    for i in range(n):
        # Domain tightening, implied by the baseline constraints.
        model += left[i] <= deck_width - min_ext[i]
        model += bottom[i] <= deck_length - min_ext[i]
        model += right[i] >= min_ext[i]
        model += top[i] >= min_ext[i]

        # Linear extents driven by the orientation Boolean.
        wx = width[i] * o[i] + length[i] * (1 - o[i])
        wy = length[i] * o[i] + width[i] * (1 - o[i])
        model += right[i] == left[i] + wx
        model += top[i] == bottom[i] + wy

    # Non-overlap: same pairs and same separation indexing as the baseline.
    for x, y in all_pairs(range(n)):
        sep = separation[classes[x] - 1][classes[y] - 1]
        b = cp.boolvar(shape=4)
        model += cp.any(b)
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