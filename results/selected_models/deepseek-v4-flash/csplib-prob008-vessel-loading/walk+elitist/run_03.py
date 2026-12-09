import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    deck_width   = data["deck_width"]
    deck_length  = data["deck_length"]
    n_containers = data["n_containers"]
    widths       = data["width"]
    lengths      = data["length"]
    classes      = data["classes"]
    separation   = data["separation"]

    model = cp.Model()

    # Decision variables
    left   = cp.intvar(0, deck_width,  shape=n_containers, name="left")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")
    dx = cp.intvar(0, max(deck_width, deck_length), shape=n_containers, name="dx")
    dy = cp.intvar(0, max(deck_width, deck_length), shape=n_containers, name="dy")
    orient = cp.intvar(0, 1, shape=n_containers, name="orient")

    # Orientation via Element
    for i in range(n_containers):
        w, l = widths[i], lengths[i]
        model += dx[i] == cp.Element([w, l], orient[i])
        model += dy[i] == cp.Element([l, w], orient[i])

    # Deck fit
    for i in range(n_containers):
        model += left[i] + dx[i] <= deck_width
        model += bottom[i] + dy[i] <= deck_length

    # Non‑overlap & separation – Boolean decomposition with exactly‑one direction
    for i, j in all_pairs(range(n_containers)):
        sep = separation[classes[i]-1][classes[j]-1]

        b_left_ij  = cp.boolvar()
        b_left_ji  = cp.boolvar()
        b_below_ij = cp.boolvar()
        b_below_ji = cp.boolvar()

        # Implications
        model += b_left_ij.implies(left[i] + dx[i] + sep <= left[j])
        model += b_left_ji.implies(left[j] + dx[j] + sep <= left[i])
        model += b_below_ij.implies(bottom[i] + dy[i] + sep <= bottom[j])
        model += b_below_ji.implies(bottom[j] + dy[j] + sep <= bottom[i])

        # Exactly one direction must hold
        model += (b_left_ij + b_left_ji + b_below_ij + b_below_ji == 1)

    # Symmetry breaking for identical containers
    for i in range(n_containers):
        for j in range(i+1, n_containers):
            if (widths[i] == widths[j] and lengths[i] == lengths[j]
                    and classes[i] == classes[j]):
                model += cp.LexLess([left[i], bottom[i]], [left[j], bottom[j]])

    # Extractor – same JSON format as baseline
    def extractor():
        left_vals   = left.value().tolist()
        bottom_vals = bottom.value().tolist()
        dx_vals     = dx.value().tolist()
        dy_vals     = dy.value().tolist()
        return {
            "left":   left_vals,
            "right":  [left_vals[i] + dx_vals[i] for i in range(n_containers)],
            "bottom": bottom_vals,
            "top":    [bottom_vals[i] + dy_vals[i] for i in range(n_containers)],
        }

    return model, extractor