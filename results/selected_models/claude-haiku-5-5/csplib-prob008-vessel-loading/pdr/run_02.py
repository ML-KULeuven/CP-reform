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

    # Rotation flag: 0 -> (width along x, length along y), 1 -> swapped
    rot = cp.boolvar(shape=n, name="rot")

    min_w = [min(width[i], length[i]) for i in range(n)]
    min_l = [min(width[i], length[i]) for i in range(n)]

    left = cp.intvar(0, deck_width, shape=n, name="left")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")
    right = cp.intvar(0, deck_width, shape=n, name="right")
    top = cp.intvar(0, deck_length, shape=n, name="top")

    for i in range(n):
        w, l = width[i], length[i]
        # Effective extents, exact because rot is Boolean
        w_eff = w + rot[i] * (l - w)
        l_eff = l + rot[i] * (w - l)
        model += (right[i] == left[i] + w_eff)
        model += (top[i] == bottom[i] + l_eff)
        # Tightened start domains (only infeasible values removed)
        model += (left[i] <= deck_width - min_w[i])
        model += (bottom[i] <= deck_length - min_l[i])

    # Pairwise non-overlap with explicit selector literals
    for x, y in all_pairs(range(n)):
        c1, c2 = classes[x], classes[y]
        sep = separation[c1 - 1][c2 - 1]
        b = cp.boolvar(shape=4, name=f"sel_{x}_{y}")
        model += b[0].implies(right[x] + sep <= left[y])
        model += b[1].implies(left[x] >= right[y] + sep)
        model += b[2].implies(top[x] + sep <= bottom[y])
        model += b[3].implies(bottom[x] >= top[y] + sep)
        model += (cp.sum(b) >= 1)

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor