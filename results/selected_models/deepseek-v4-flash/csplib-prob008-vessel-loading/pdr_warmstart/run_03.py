import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Vessel loading model with:
    - Orientation Boolean variables (non‑square containers only)
    - Fixed orientation for square containers
    - Redundant domain bounds on extents
    - Total area constraint
    - Strong symmetry breaking: (left, top, bottom, right) chain for identical containers
    - Reified separation constraints with mutual exclusivity
    """
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # Decision variables
    left   = cp.intvar(0, deck_width,  shape=n, name="left")
    right  = cp.intvar(0, deck_width,  shape=n, name="right")
    top    = cp.intvar(0, deck_length, shape=n, name="top")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")
    rot    = cp.boolvar(shape=n, name="rot")  # True = rotated

    # Container shape and orientation
    for i in range(n):
        w, l = width[i], length[i]
        if w == l:  # square – no rotation possible
            model += ~rot[i]
            model += (right[i] - left[i] == w) & (top[i] - bottom[i] == l)
        else:
            model += rot[i].implies((right[i] - left[i] == w) & (top[i] - bottom[i] == l))
            model += (~rot[i]).implies((right[i] - left[i] == l) & (top[i] - bottom[i] == w))

        # Redundant domain bounds (cheap propagation)
        model += left[i] <= deck_width - min(w, l)
        model += bottom[i] <= deck_length - min(w, l)
        model += right[i] - left[i] >= min(w, l)
        model += top[i] - bottom[i] >= min(w, l)

    # Total area constraint (necessary condition)
    total_area = cp.sum([width[i] * length[i] for i in range(n)])
    model += total_area <= deck_width * deck_length

    # ----- Symmetry breaking for identical containers -----
    groups = {}
    for i in range(n):
        dim_key = (min(width[i], length[i]), max(width[i], length[i]))
        key = (classes[i], dim_key)
        groups.setdefault(key, []).append(i)

    for idx_list in groups.values():
        if len(idx_list) > 1:
            idx_list.sort()
            for k in range(1, len(idx_list)):
                i, j = idx_list[k-1], idx_list[k]
                # Lexicographic total order on (left, top, bottom, right)
                model += left[i] <= left[j]
                leq_left = (left[i] == left[j])
                model += leq_left.implies(top[i] <= top[j])
                leq_lt = leq_left & (top[i] == top[j])
                model += leq_lt.implies(bottom[i] <= bottom[j])
                leq_ltb = leq_lt & (bottom[i] == bottom[j])
                model += leq_ltb.implies(right[i] <= right[j])

    # ----- Reified separation constraints -----
    for x, y in all_pairs(range(n)):
        c1, c2 = classes[x] - 1, classes[y] - 1
        d = separation[c1][c2]

        # Four Boolean variables representing relative positions
        left_of  = cp.boolvar(name=f"le_{x}_{y}")
        right_of = cp.boolvar(name=f"ri_{x}_{y}")
        below    = cp.boolvar(name=f"be_{x}_{y}")
        above    = cp.boolvar(name=f"ab_{x}_{y}")

        # At least one placement must hold
        model += left_of | right_of | below | above

        # Implications
        model += left_of.implies(right[x] + d <= left[y])
        model += right_of.implies(left[x] >= right[y] + d)
        model += below.implies(top[x] + d <= bottom[y])
        model += above.implies(bottom[x] >= top[y] + d)

        # Mutual exclusivity – encourages solver to commit early
        model += ~left_of | ~right_of
        model += ~left_of | ~below
        model += ~left_of | ~above
        model += ~right_of | ~below
        model += ~right_of | ~above
        model += ~below | ~above

    def extractor():
        return {
            "left":   left.value().tolist(),
            "right":  right.value().tolist(),
            "top":    top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor