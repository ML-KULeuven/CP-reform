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

    left = cp.intvar(0, deck_width, shape=n, name="left")
    right = cp.intvar(0, deck_width, shape=n, name="right")
    top = cp.intvar(0, deck_length, shape=n, name="top")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")

    # Orientation booleans: rot=0 -> (width along x, length along y); rot=1 -> swapped
    rot = cp.boolvar(shape=n, name="rot")

    for i in range(n):
        w_i, l_i = width[i], length[i]
        # Extent along x and y expressed linearly in the orientation bit
        model += right[i] - left[i] == w_i + (l_i - w_i) * rot[i]
        model += top[i] - bottom[i] == l_i + (w_i - l_i) * rot[i]

    # Pairwise separation: one Boolean per direction choice, exactly the four original cases
    for x, y in all_pairs(range(n)):
        sep = separation[classes[x] - 1][classes[y] - 1]
        d = cp.boolvar(shape=4, name=f"d_{x}_{y}")
        model += cp.sum(d) >= 1
        model += d[0].implies(right[x] + sep <= left[y])
        model += d[1].implies(left[x] >= right[y] + sep)
        model += d[2].implies(top[x] + sep <= bottom[y])
        model += d[3].implies(bottom[x] >= top[y] + sep)

    # Redundant area bound (implied by non-overlap, helps early pruning)
    model += cp.sum([width[i] * length[i] for i in range(n)]) <= deck_width * deck_length

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor