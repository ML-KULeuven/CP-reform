import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Builds the vessel loading problem with reified no‑overlap constraints.
    """
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # Coordinates
    left   = cp.intvar(0, deck_width, shape=n_containers, name="left")
    right  = cp.intvar(0, deck_width, shape=n_containers, name="right")
    top    = cp.intvar(0, deck_length, shape=n_containers, name="top")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # Shape (rotation allowed)
    for i in range(n_containers):
        model += ((right[i] - left[i] == width[i]) & (top[i] - bottom[i] == length[i])) | (
            (right[i] - left[i] == length[i]) & (top[i] - bottom[i] == width[i])
        )

    # Redundant area constraint (helps early infeasibility detection)
    total_area = cp.sum(width[i] * length[i] for i in range(n_containers))
    model += (total_area <= deck_width * deck_length)

    # Pairwise no‑overlap with separation, using reified Booleans
    for i, j in all_pairs(range(n_containers)):
        c1, c2 = classes[i], classes[j]
        sep = separation[c1 - 1][c2 - 1]

        # Four Boolean variables indicating relative placement
        left_of  = cp.boolvar(name=f"left_{i}_{j}")
        right_of = cp.boolvar(name=f"right_{i}_{j}")
        below_of = cp.boolvar(name=f"below_{i}_{j}")
        above_of = cp.boolvar(name=f"above_{i}_{j}")

        # Implications
        model += left_of.implies(right[i] + sep <= left[j])
        model += right_of.implies(right[j] + sep <= left[i])
        model += below_of.implies(top[i] + sep <= bottom[j])
        model += above_of.implies(top[j] + sep <= bottom[i])

        # At least one relative placement must hold
        model += (left_of + right_of + below_of + above_of >= 1)

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor