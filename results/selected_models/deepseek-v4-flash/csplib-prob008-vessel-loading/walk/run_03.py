import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Vessel loading model with tightened bounds and reified pairwise constraints.
    """
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = np.array(data["width"])
    length = np.array(data["length"])
    classes = np.array(data["classes"])
    separation = np.array(data["separation"])

    model = cp.Model()

    # Decision variables: bottom-left corner and orientation
    x = cp.intvar(0, deck_width, shape=n_containers, name="x")
    y = cp.intvar(0, deck_length, shape=n_containers, name="y")
    orient = cp.boolvar(shape=n_containers, name="orient")  # 0 = normal, 1 = rotated

    # Computed dimensions after rotation
    w_used = cp.cpm_array([orient[i] * length[i] + (1 - orient[i]) * width[i] for i in range(n_containers)])
    l_used = cp.cpm_array([orient[i] * width[i] + (1 - orient[i]) * length[i] for i in range(n_containers)])

    # Right and top edges
    right = cp.cpm_array([x[i] + w_used[i] for i in range(n_containers)])
    top = cp.cpm_array([y[i] + l_used[i] for i in range(n_containers)])

    # Fit constraints
    for i in range(n_containers):
        model += (right[i] <= deck_width)
        model += (top[i] <= deck_length)

    # Tightened implied bounds (redundant, but prune early)
    min_dim = np.minimum(width, length)
    for i in range(n_containers):
        model += (x[i] <= deck_width - min_dim[i])
        model += (y[i] <= deck_length - min_dim[i])

    # Redundant area constraint (implied by non-overlap)
    total_area = cp.sum(w_used * l_used)
    model += (total_area <= deck_width * deck_length)

    # Pairwise no-overlap + separation constraints with reified booleans
    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            c1, c2 = classes[i], classes[j]
            sep = int(separation[c1 - 1, c2 - 1])

            # Auxiliary boolean variables for the four relative positions
            b_left = cp.boolvar(name=f"b_left_{i}_{j}")
            b_right = cp.boolvar(name=f"b_right_{i}_{j}")
            b_below = cp.boolvar(name=f"b_below_{i}_{j}")
            b_above = cp.boolvar(name=f"b_above_{i}_{j}")

            model += (b_left | b_right | b_below | b_above)  # at least one holds
            model += b_left.implies(right[i] + sep <= x[j])
            model += b_right.implies(right[j] + sep <= x[i])
            model += b_below.implies(top[i] + sep <= y[j])
            model += b_above.implies(top[j] + sep <= y[i])

    def extractor():
        x_val = x.value()
        y_val = y.value()
        orient_val = orient.value()
        left_list = []
        right_list = []
        top_list = []
        bottom_list = []
        for i in range(n_containers):
            l = int(x_val[i])
            b = int(y_val[i])
            if orient_val[i] == 0:  # normal
                r = l + int(width[i])
                t = b + int(length[i])
            else:  # rotated
                r = l + int(length[i])
                t = b + int(width[i])
            left_list.append(l)
            right_list.append(r)
            top_list.append(t)
            bottom_list.append(b)
        return {
            "left": left_list,
            "right": right_list,
            "top": top_list,
            "bottom": bottom_list,
        }

    return model, extractor