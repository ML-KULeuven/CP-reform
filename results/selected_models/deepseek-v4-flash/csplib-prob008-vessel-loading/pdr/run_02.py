import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Vessel loading with table orientation, LexLess symmetry breaking,
    and explicit Boolean representation for pairwise separation constraints.
    """
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    widths = data["width"]
    lengths = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # Position variables (lower-left corner)
    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # Orientation: 0 = normal, 1 = rotated
    orient = cp.boolvar(shape=n_containers, name="orient")

    # Actual dimensions after orientation
    actual_width = cp.intvar(0, deck_width, shape=n_containers, name="actual_width")
    actual_length = cp.intvar(0, deck_length, shape=n_containers, name="actual_length")

    for i in range(n_containers):
        w = widths[i]
        l = lengths[i]
        if w == l:
            # Square container: fix orientation and dimensions
            model += orient[i] == 0
            model += actual_width[i] == w
            model += actual_length[i] == l
        else:
            # Table constraint: exactly two allowed configurations
            model += cp.Table([orient[i], actual_width[i], actual_length[i]],
                              [[0, w, l],
                               [1, l, w]])

    # Containers inside deck
    model += (left + actual_width <= deck_width)
    model += (bottom + actual_length <= deck_length)

    # Pairwise no-overlap with separation – explicit Boolean encoding
    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            ci = classes[i] - 1
            cj = classes[j] - 1
            sep = separation[ci][cj]

            # Four Boolean variables for the four placement directions
            b_left_of = cp.boolvar(name=f"b_left_{i}_{j}")   # i is to the left of j
            b_right_of = cp.boolvar(name=f"b_right_{i}_{j}") # i is to the right of j
            b_below = cp.boolvar(name=f"b_below_{i}_{j}")    # i is below j
            b_above = cp.boolvar(name=f"b_above_{i}_{j}")    # i is above j

            # Implications to the actual inequalities
            model += b_left_of.implies(left[i] + actual_width[i] + sep <= left[j])
            model += b_right_of.implies(left[j] + actual_width[j] + sep <= left[i])
            model += b_below.implies(bottom[i] + actual_length[i] + sep <= bottom[j])
            model += b_above.implies(bottom[j] + actual_length[j] + sep <= bottom[i])

            # At least one direction must hold
            model += b_left_of + b_right_of + b_below + b_above >= 1

            # Mutual exclusion: cannot be both left and right, or both above and below
            model += b_left_of + b_right_of <= 1
            model += b_below + b_above <= 1

    # Symmetry breaking: order identical containers by (orient, left, bottom)
    groups = {}
    for i in range(n_containers):
        key = (widths[i], lengths[i], classes[i])
        groups.setdefault(key, []).append(i)

    for _, indices in groups.items():
        if len(indices) > 1:
            indices.sort()
            for a, b in zip(indices, indices[1:]):
                model += cp.LexLess(
                    [orient[a], left[a], bottom[a]],
                    [orient[b], left[b], bottom[b]]
                )

    # Derived coordinates for the extractor
    right = left + actual_width
    top = bottom + actual_length

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor