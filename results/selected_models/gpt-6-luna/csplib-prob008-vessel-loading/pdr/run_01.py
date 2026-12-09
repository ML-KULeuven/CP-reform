import cpmpy as cp


def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    rot = cp.boolvar(shape=n, name="rot")
    x = cp.intvar(0, deck_width, shape=n, name="x")
    y = cp.intvar(0, deck_length, shape=n, name="y")

    # Keep only orientations that can fit each container on the deck.
    feasible_orientations = []
    for i in range(n):
        options = []
        if width[i] <= deck_width and length[i] <= deck_length:
            options.append((0, width[i], length[i]))
        if length[i] <= deck_width and width[i] <= deck_length:
            options.append((1, length[i], width[i]))
        feasible_orientations.append(options)

        if not options:
            model += cp.BoolVal(False)
        elif len(options) == 1:
            model += rot[i] == options[0][0]

    dx = [width[i] + (length[i] - width[i]) * rot[i] for i in range(n)]
    dy = [length[i] + (width[i] - length[i]) * rot[i] for i in range(n)]

    for i in range(n):
        model += x[i] + dx[i] <= deck_width
        model += y[i] + dy[i] <= deck_length

    for i in range(n):
        for j in range(i + 1, n):
            sep = separation[classes[i] - 1][classes[j] - 1]

            # Minima are taken only over orientations that fit individually.
            min_dx_i = min((opt[1] for opt in feasible_orientations[i]), default=deck_width + 1)
            min_dx_j = min((opt[1] for opt in feasible_orientations[j]), default=deck_width + 1)
            min_dy_i = min((opt[2] for opt in feasible_orientations[i]), default=deck_length + 1)
            min_dy_j = min((opt[2] for opt in feasible_orientations[j]), default=deck_length + 1)

            directions = []

            if min_dx_i + sep + min_dx_j <= deck_width:
                before_x = cp.boolvar(name=f"before_x_{i}_{j}")
                after_x = cp.boolvar(name=f"after_x_{i}_{j}")
                model += before_x.implies(x[i] + dx[i] + sep <= x[j])
                model += after_x.implies(x[j] + dx[j] + sep <= x[i])
                directions.extend([before_x, after_x])

            if min_dy_i + sep + min_dy_j <= deck_length:
                below_y = cp.boolvar(name=f"below_y_{i}_{j}")
                above_y = cp.boolvar(name=f"above_y_{i}_{j}")
                model += below_y.implies(y[i] + dy[i] + sep <= y[j])
                model += above_y.implies(y[j] + dy[j] + sep <= y[i])
                directions.extend([below_y, above_y])

            if directions:
                model += cp.sum(directions) >= 1
            else:
                model += cp.BoolVal(False)

    def extractor():
        rot_values = rot.value().tolist()
        x_values = x.value().tolist()
        y_values = y.value().tolist()

        left = []
        right = []
        bottom = []
        top = []
        for i in range(n):
            w = length[i] if rot_values[i] else width[i]
            h = width[i] if rot_values[i] else length[i]
            left.append(x_values[i])
            right.append(x_values[i] + w)
            bottom.append(y_values[i])
            top.append(y_values[i] + h)

        return {
            "left": left,
            "right": right,
            "top": top,
            "bottom": bottom,
        }

    return model, extractor