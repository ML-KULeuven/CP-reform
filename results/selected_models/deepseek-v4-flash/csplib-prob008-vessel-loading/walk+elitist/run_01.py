import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Vessel loading with reified pairwise positioning (leftOf / below) and rotation booleans.
    No symmetry breaking.
    """
    deck_width   = data["deck_width"]
    deck_length  = data["deck_length"]
    n_containers = data["n_containers"]
    widths       = data["width"]
    lengths      = data["length"]
    classes      = data["classes"]
    separation   = data["separation"]

    model = cp.Model()

    # ---------- decision variables ----------
    rot    = cp.boolvar(shape=n_containers, name="rot")
    left   = cp.intvar(0, deck_width,  shape=n_containers, name="left")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # effective dimensions after rotation
    w_eff = [widths[i] + (lengths[i] - widths[i]) * rot[i] for i in range(n_containers)]
    h_eff = [lengths[i] + (widths[i] - lengths[i]) * rot[i] for i in range(n_containers)]

    # ---------- shape & deck boundaries ----------
    for i in range(n_containers):
        model += (left[i] + w_eff[i] <= deck_width)
        model += (bottom[i] + h_eff[i] <= deck_length)

    # ---------- redundant area constraint ----------
    total_area = sum(widths[i] * lengths[i] for i in range(n_containers))
    model += (total_area <= deck_width * deck_length)

    # ---------- reified pairwise positioning constraints ----------
    leftOf = cp.boolvar(shape=(n_containers, n_containers), name="leftOf")
    below  = cp.boolvar(shape=(n_containers, n_containers), name="below")

    for i, j in all_pairs(range(n_containers)):
        sep = separation[classes[i]-1][classes[j]-1]

        # at least one relation must hold
        model += (leftOf[i][j] | leftOf[j][i] | below[i][j] | below[j][i])

        # implications
        model += leftOf[i][j].implies(left[i] + w_eff[i] + sep <= left[j])
        model += leftOf[j][i].implies(left[j] + w_eff[j] + sep <= left[i])
        model += below[i][j].implies(bottom[i] + h_eff[i] + sep <= bottom[j])
        model += below[j][i].implies(bottom[j] + h_eff[j] + sep <= bottom[i])

    # ---------- extractor ----------
    def extractor():
        rot_vals   = rot.value()
        left_vals  = left.value()
        bottom_vals = bottom.value()
        right_vals = []
        top_vals   = []
        for i in range(n_containers):
            wv = widths[i] + (lengths[i] - widths[i]) * rot_vals[i]
            hv = lengths[i] + (widths[i] - lengths[i]) * rot_vals[i]
            right_vals.append(int(left_vals[i] + wv))
            top_vals.append(int(bottom_vals[i] + hv))
        return {
            "left":   [int(v) for v in left_vals],
            "right":  right_vals,
            "top":    top_vals,
            "bottom": [int(v) for v in bottom_vals],
        }

    return model, extractor