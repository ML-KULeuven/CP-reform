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

    # Decision variables: corner, orientation, explicit dimensions
    x = cp.intvar(0, deck_width, shape=n, name="x")
    y = cp.intvar(0, deck_length, shape=n, name="y")
    orient = cp.boolvar(shape=n, name="orient")
    dim_x = cp.intvar(0, max(width + length), shape=n, name="dim_x")
    dim_y = cp.intvar(0, max(width + length), shape=n, name="dim_y")

    # Orientation ↔ dimensions (reified implications)
    for i in range(n):
        model += (orient[i] == 0).implies((dim_x[i] == width[i]) & (dim_y[i] == length[i]))
        model += (orient[i] == 1).implies((dim_x[i] == length[i]) & (dim_y[i] == width[i]))

    # Orientation forcing based on dimension vs deck size
    for i in range(n):
        if width[i] > deck_width:
            model += orient[i] == 1
        if length[i] > deck_width:
            model += orient[i] == 0
        if width[i] > deck_length:
            model += orient[i] == 0
        if length[i] > deck_length:
            model += orient[i] == 1

    # Fit on deck
    for i in range(n):
        model += x[i] + dim_x[i] <= deck_width
        model += y[i] + dim_y[i] <= deck_length

    # Redundant total area constraint (early infeasibility detection)
    model += cp.sum(width[i] * length[i] for i in range(n)) <= deck_width * deck_length

    # Stronger symmetry breaking: strict total order for identical containers
    identical = [(i, j) for i in range(n) for j in range(i+1, n)
                 if width[i] == width[j] and length[i] == length[j] and classes[i] == classes[j]]
    for i, j in identical:
        # (x[i] < x[j]) or (x[i]==x[j] and y[i] < y[j])
        model += (x[i] < x[j]) | ((x[i] == x[j]) & (y[i] < y[j]))

    # Non‑overlap and separation: reified Booleans with ExactlyOne per pair
    for i, j in all_pairs(range(n)):
        c1, c2 = classes[i], classes[j]
        s = separation[c1 - 1][c2 - 1]

        # Four Booleans: left, right, above, below
        l = cp.boolvar(name=f"l_{i}_{j}")
        r = cp.boolvar(name=f"r_{i}_{j}")
        u = cp.boolvar(name=f"u_{i}_{j}")
        d = cp.boolvar(name=f"d_{i}_{j}")

        model += l.implies(x[i] + dim_x[i] + s <= x[j])
        model += r.implies(x[j] + dim_x[j] + s <= x[i])
        model += u.implies(y[i] + dim_y[i] + s <= y[j])
        model += d.implies(y[j] + dim_y[j] + s <= y[i])

        # Exactly one placement direction must hold
        model += cp.sum([l, r, u, d]) == 1

    def extractor():
        x_vals = x.value().tolist()
        y_vals = y.value().tolist()
        orient_vals = orient.value().tolist()
        left_vals = x_vals
        bottom_vals = y_vals
        right_vals = []
        top_vals = []
        for i in range(n):
            if orient_vals[i] == 0:
                w = width[i]
                l = length[i]
            else:
                w = length[i]
                l = width[i]
            right_vals.append(left_vals[i] + w)
            top_vals.append(bottom_vals[i] + l)
        return {
            "left": left_vals,
            "right": right_vals,
            "top": top_vals,
            "bottom": bottom_vals,
        }

    return model, extractor