import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    deck_width  = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width  = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # --- Variables ---
    x = cp.intvar(0, deck_width,  shape=n_containers, name="x")
    y = cp.intvar(0, deck_length, shape=n_containers, name="y")
    orient = cp.boolvar(shape=n_containers, name="orient")

    w_eff = []
    l_eff = []
    right = []
    top   = []
    for i in range(n_containers):
        w_i = width[i]
        l_i = length[i]
        # effective dimensions depending on orientation
        we = w_i + (l_i - w_i) * orient[i]
        le = l_i + (w_i - l_i) * orient[i]
        w_eff.append(we)
        l_eff.append(le)
        right.append(x[i] + we)
        top.append(y[i] + le)

        model += (right[i] <= deck_width)
        model += (top[i]   <= deck_length)

    # --- Total area constraint ---
    model += cp.sum([width[i] * length[i] for i in range(n_containers)]) <= deck_width * deck_length

    # --- Symmetry breaking among identical containers ---
    groups = {}
    for i in range(n_containers):
        key = (width[i], length[i], classes[i])
        groups.setdefault(key, []).append(i)
    for grp in groups.values():
        if len(grp) <= 1:
            continue
        grp.sort()
        for a, b in zip(grp, grp[1:]):
            model += cp.LexLessEq([x[a], y[a], orient[a]],
                                  [x[b], y[b], orient[b]])

    # --- Redundant 2D cumulative constraints ---
    model += cp.Cumulative(start=y, duration=l_eff, end=top,
                           demand=w_eff, capacity=deck_width)
    model += cp.Cumulative(start=x, duration=w_eff, end=right,
                           demand=l_eff, capacity=deck_length)

    # --- Pairwise non‑overlap + separation with boolean decomposition ---
    for i, j in all_pairs(range(n_containers)):
        sep = separation[classes[i]-1][classes[j]-1]

        left_ij   = cp.boolvar(name=f"L_{i}_{j}")
        right_ij  = cp.boolvar(name=f"R_{i}_{j}")
        below_ij  = cp.boolvar(name=f"B_{i}_{j}")
        above_ij  = cp.boolvar(name=f"A_{i}_{j}")

        model += (left_ij + right_ij + below_ij + above_ij == 1)

        model += left_ij.implies(right[i] + sep <= x[j])
        model += right_ij.implies(right[j] + sep <= x[i])
        model += below_ij.implies(top[i] + sep <= y[j])
        model += above_ij.implies(top[j] + sep <= y[i])

    # --- Extractor ---
    def extractor():
        left_vals = x.value().tolist()
        bottom_vals = y.value().tolist()
        right_vals = [(x[i].value() +
                       width[i] + (length[i] - width[i]) * orient[i].value())
                      for i in range(n_containers)]
        top_vals = [(y[i].value() +
                     length[i] + (width[i] - length[i]) * orient[i].value())
                    for i in range(n_containers)]
        return {
            "left": left_vals,
            "right": right_vals,
            "top": top_vals,
            "bottom": bottom_vals
        }

    return model, extractor