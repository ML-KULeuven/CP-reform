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

    # Orientation: rot[i]=0 -> width along x, length along y; rot[i]=1 -> swapped
    rot = cp.boolvar(shape=n, name="rot")

    # Tightened domains (a container must fit within the deck in its smaller extent)
    min_ext = [min(width[i], length[i]) for i in range(n)]
    left = cp.intvar(0, max(0, deck_width - min(min_ext) if n > 0 else deck_width), shape=n, name="left")
    bottom = cp.intvar(0, max(0, deck_length - min(min_ext) if n > 0 else deck_length), shape=n, name="bottom")
    right = cp.intvar(0, deck_width, shape=n, name="right")
    top = cp.intvar(0, deck_length, shape=n, name="top")

    # Linear shape constraints driven by the orientation Boolean
    for i in range(n):
        model += right[i] == left[i] + width[i] + rot[i] * (length[i] - width[i])
        model += top[i] == bottom[i] + length[i] + rot[i] * (width[i] - length[i])

    # Pairwise non-overlap with explicit selector Booleans
    for x, y in all_pairs(range(n)):
        sep = separation[classes[x] - 1][classes[y] - 1]
        s = cp.boolvar(shape=4)
        model += cp.sum(s) >= 1
        model += s[0].implies(right[x] + sep <= left[y])
        model += s[1].implies(left[x] >= right[y] + sep)
        model += s[2].implies(top[x] + sep <= bottom[y])
        model += s[3].implies(bottom[x] >= top[y] + sep)

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor