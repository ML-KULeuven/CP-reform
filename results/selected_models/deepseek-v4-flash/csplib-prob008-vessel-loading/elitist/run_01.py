import cpmpy as cp
from cpmpy.expressions.utils import all_pairs
from collections import defaultdict

def build_model(data):
    deck_width   = data["deck_width"]
    deck_length  = data["deck_length"]
    n_containers = data["n_containers"]
    widths       = data["width"]
    lengths      = data["length"]
    classes      = data["classes"]
    separation   = data["separation"]

    model = cp.Model()

    # ------------------------------------------------------------
    # Decision variables
    # ------------------------------------------------------------
    left   = cp.intvar(0, deck_width,  shape=n_containers, name="left")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")
    right  = cp.intvar(0, deck_width,  shape=n_containers, name="right")
    top    = cp.intvar(0, deck_length, shape=n_containers, name="top")
    orientation = cp.boolvar(shape=n_containers, name="orientation")   # 0 = original, 1 = rotated

    # ------------------------------------------------------------
    # Link right/left and top/bottom with orientation
    # ------------------------------------------------------------
    for i in range(n_containers):
        w = widths[i]
        l = lengths[i]
        model += (right[i] - left[i] == (1 - orientation[i]) * w + orientation[i] * l)
        model += (top[i] - bottom[i] == (1 - orientation[i]) * l + orientation[i] * w)
        model += (right[i] <= deck_width)
        model += (top[i]   <= deck_length)

    # Fix orientation for square containers
    for i in range(n_containers):
        if widths[i] == lengths[i]:
            model += (orientation[i] == 0)

    # ------------------------------------------------------------
    # Non‑overlap and separation (boolean decomposition)
    # ------------------------------------------------------------
    for i, j in all_pairs(range(n_containers)):
        c1, c2 = classes[i], classes[j]
        sep = separation[c1 - 1][c2 - 1]

        b_left  = cp.boolvar(name=f"l_{i}_{j}")
        b_right = cp.boolvar(name=f"r_{i}_{j}")
        b_below = cp.boolvar(name=f"b_{i}_{j}")
        b_above = cp.boolvar(name=f"a_{i}_{j}")

        model += b_left.implies( right[i] + sep <= left[j] )
        model += b_right.implies( left[i] >= right[j] + sep )
        model += b_below.implies( top[i] + sep <= bottom[j] )
        model += b_above.implies( bottom[i] >= top[j] + sep )

        model += (b_left + b_right + b_below + b_above >= 1)

    # ------------------------------------------------------------
    # Symmetry breaking – translation to origin
    # ------------------------------------------------------------
    min_left   = cp.intvar(0, deck_width,  name="min_left")
    min_bottom = cp.intvar(0, deck_length, name="min_bottom")
    model += (min_left == 0)
    model += (min_bottom == 0)
    for i in range(n_containers):
        model += (min_left   <= left[i])
        model += (min_bottom <= bottom[i])

    # ------------------------------------------------------------
    # Symmetry breaking – identical containers (same dimensions & class)
    # ------------------------------------------------------------
    groups = defaultdict(list)
    for i in range(n_containers):
        dims = (min(widths[i], lengths[i]), max(widths[i], lengths[i]))
        groups[(dims, classes[i])].append(i)

    for idx_list in groups.values():
        if len(idx_list) > 1:
            # Enforce lexicographic order (left, bottom) for this group
            for k in range(len(idx_list) - 1):
                a, b = idx_list[k], idx_list[k+1]
                # Ensure (left[a], bottom[a]) <= (left[b], bottom[b]) lexicographically
                model += cp.LexLessEq([left[a], bottom[a]], [left[b], bottom[b]])

    # ------------------------------------------------------------
    # Solution extractor
    # ------------------------------------------------------------
    def extractor():
        return {
            "left":   left.value().tolist(),
            "right":  right.value().tolist(),
            "top":    top.value().tolist(),
            "bottom": bottom.value().tolist()
        }

    return model, extractor