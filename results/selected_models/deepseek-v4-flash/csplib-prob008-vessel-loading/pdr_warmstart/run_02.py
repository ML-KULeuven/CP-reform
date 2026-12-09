import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # Minimum dimension per container (used for domain tightening)
    min_dim = [min(width[i], length[i]) for i in range(n_containers)]

    # Decision variables with tightened domains
    left = cp.intvar(0, 0, shape=n_containers, name="left")
    right = cp.intvar(0, 0, shape=n_containers, name="right")
    top = cp.intvar(0, 0, shape=n_containers, name="top")
    bottom = cp.intvar(0, 0, shape=n_containers, name="bottom")

    for i in range(n_containers):
        left[i] = cp.intvar(0, deck_width - min_dim[i], name=f"left_{i}")
        right[i] = cp.intvar(min_dim[i], deck_width, name=f"right_{i}")
        bottom[i] = cp.intvar(0, deck_length - min_dim[i], name=f"bottom_{i}")
        top[i] = cp.intvar(min_dim[i], deck_length, name=f"top_{i}")

    # Redundant total area constraint (necessary condition)
    total_area = sum(width[i] * length[i] for i in range(n_containers))
    model += (total_area <= deck_width * deck_length)

    # Orientation: simple disjunction (no reified booleans)
    for i in range(n_containers):
        w = width[i]
        l = length[i]
        model += (
            ((right[i] - left[i] == w) & (top[i] - bottom[i] == l)) |
            ((right[i] - left[i] == l) & (top[i] - bottom[i] == w))
        )

    # Symmetry breaking: fix orientation of first container to normal if both orientations possible
    w0, l0 = width[0], length[0]
    both_fit = (w0 <= deck_width and l0 <= deck_length) and (l0 <= deck_width and w0 <= deck_length)
    if both_fit:
        model += ((right[0] - left[0] == w0) & (top[0] - bottom[0] == l0))

    # Symmetry breaking: order identical containers (same class, width, length) by left coordinate
    for i in range(n_containers):
        for j in range(i+1, n_containers):
            if (classes[i] == classes[j] and
                width[i] == width[j] and
                length[i] == length[j]):
                # identical containers: enforce non‑decreasing left coordinate
                model += (left[i] <= left[j])

    # Pairwise non‑overlap + class separation: reified encoding
    for x, y in all_pairs(range(n_containers)):
        c1, c2 = classes[x], classes[y]
        sep = separation[c1 - 1][c2 - 1]

        # Boolean variables for each relative position
        lr = cp.boolvar(name=f"lr_{x}_{y}")   # x left of y
        rl = cp.boolvar(name=f"rl_{x}_{y}")   # x right of y
        ud = cp.boolvar(name=f"ud_{x}_{y}")   # x under y
        du = cp.boolvar(name=f"du_{x}_{y}")   # x above y

        # At least one of the four must hold
        model += lr | rl | ud | du

        # Implications linking booleans to inequalities
        model += lr.implies(right[x] + sep <= left[y])
        model += rl.implies(left[x] >= right[y] + sep)
        model += ud.implies(top[x] + sep <= bottom[y])
        model += du.implies(bottom[x] >= top[y] + sep)

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor