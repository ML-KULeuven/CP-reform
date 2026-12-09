import cpmpy as cp
import itertools


def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # bottom‑left corners (tight bounds)
    x = [cp.intvar(0, deck_width - min(width[i], length[i]), name=f"x_{i}") for i in range(n)]
    y = [cp.intvar(0, deck_length - min(width[i], length[i]), name=f"y_{i}") for i in range(n)]

    # dimension variables and orientation (linear encoding)
    dim_h = [None] * n
    dim_v = [None] * n
    orient = [None] * n

    for i in range(n):
        w, l = width[i], length[i]
        if w == l:  # square – fixed orientation
            dim_h[i] = cp.intvar(w, w, name=f"h_{i}")
            dim_v[i] = cp.intvar(l, l, name=f"v_{i}")
        else:
            orient[i] = cp.boolvar(name=f"orient_{i}")
            min_dim = min(w, l)
            max_dim = max(w, l)
            dim_h[i] = cp.intvar(min_dim, max_dim, name=f"h_{i}")
            dim_v[i] = cp.intvar(min_dim, max_dim, name=f"v_{i}")
            # linear encoding (no reified conjunctions)
            model += dim_h[i] == w + (l - w) * orient[i]
            model += dim_v[i] == l + (w - l) * orient[i]

    # symmetry breaking for identical containers
    for i in range(n):
        for j in range(i + 1, n):
            if width[i] == width[j] and length[i] == length[j] and classes[i] == classes[j]:
                if orient[i] is None:  # both square
                    model += cp.LexLessEq([x[i], y[i]], [x[j], y[j]])
                else:  # both non‑square
                    model += cp.LexLessEq([orient[i], x[i], y[i]],
                                          [orient[j], x[j], y[j]])

    # deck fit constraints
    for i in range(n):
        model += (x[i] + dim_h[i] <= deck_width)
        model += (y[i] + dim_v[i] <= deck_length)

    # pairwise separation encoded with auxiliary Boolean variables
    for i in range(n):
        for j in range(i + 1, n):
            ci = classes[i] - 1
            cj = classes[j] - 1
            s = separation[ci][cj]

            # four Boolean choice variables
            left_ij = cp.boolvar(name=f"left_{i}_{j}")
            right_ij = cp.boolvar(name=f"right_{i}_{j}")
            below_ij = cp.boolvar(name=f"below_{i}_{j}")
            above_ij = cp.boolvar(name=f"above_{i}_{j}")

            # implications
            model += left_ij.implies(x[i] + dim_h[i] + s <= x[j])
            model += right_ij.implies(x[j] + dim_h[j] + s <= x[i])
            model += below_ij.implies(y[i] + dim_v[i] + s <= y[j])
            model += above_ij.implies(y[j] + dim_v[j] + s <= y[i])

            # at least one direction must hold
            model += left_ij | right_ij | below_ij | above_ij

    def extractor():
        left, right, top, bottom = [], [], [], []
        for i in range(n):
            xi = x[i].value()
            yi = y[i].value()
            hi = dim_h[i].value()
            vi = dim_v[i].value()
            left.append(xi)
            bottom.append(yi)
            right.append(xi + hi)
            top.append(yi + vi)
        return {
            "left": left,
            "right": right,
            "top": top,
            "bottom": bottom
        }

    return model, extractor