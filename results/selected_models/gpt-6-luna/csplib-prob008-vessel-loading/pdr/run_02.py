import cpmpy as cp


def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    widths = data["width"]
    lengths = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # A necessary condition, since rotation preserves container area.
    model += cp.sum([widths[i] * lengths[i] for i in range(n)]) <= (
        deck_width * deck_length
    )

    rotated = cp.boolvar(shape=n, name="rotated")

    horizontal = []
    vertical = []
    min_horizontal = []
    min_vertical = []
    left = []
    bottom = []

    for i in range(n):
        orientations = list(dict.fromkeys([
            (widths[i], lengths[i]),
            (lengths[i], widths[i]),
        ]))
        fitting = [
            (w, h) for w, h in orientations
            if w <= deck_width and h <= deck_length
        ]

        if not fitting:
            model += (0 == 1)
            # Keep all variable domains and expressions valid in the
            # already-infeasible model.
            fitting = [(widths[i], lengths[i])]

        if (widths[i], lengths[i]) not in fitting:
            model += rotated[i] == 1
        elif (lengths[i], widths[i]) not in fitting:
            model += rotated[i] == 0

        min_w = min(w for w, _ in fitting)
        min_h = min(h for _, h in fitting)

        # Tight coordinate domains from the smallest fitting extents.
        x = cp.intvar(0, max(0, deck_width - min_w), name=f"left_{i}")
        y = cp.intvar(0, max(0, deck_length - min_h), name=f"bottom_{i}")

        w = widths[i] + (lengths[i] - widths[i]) * rotated[i]
        h = lengths[i] + (widths[i] - lengths[i]) * rotated[i]

        model += x + w <= deck_width
        model += y + h <= deck_length

        left.append(x)
        bottom.append(y)
        horizontal.append(w)
        vertical.append(h)
        min_horizontal.append(min_w)
        min_vertical.append(min_h)

    # Break symmetry under reflection across the deck's vertical centerline.
    if n > 0:
        model += left[0] <= deck_width - left[0] - horizontal[0]

    for i in range(n):
        for j in range(i + 1, n):
            sep = separation[classes[i] - 1][classes[j] - 1]
            directions = []

            if min_horizontal[i] + min_horizontal[j] + sep <= deck_width:
                left_of = cp.boolvar(name=f"left_of_{i}_{j}")
                right_of = cp.boolvar(name=f"right_of_{i}_{j}")
                model += left_of.implies(
                    left[i] + horizontal[i] + sep <= left[j]
                )
                model += right_of.implies(
                    left[j] + horizontal[j] + sep <= left[i]
                )
                directions.extend([left_of, right_of])

            if min_vertical[i] + min_vertical[j] + sep <= deck_length:
                below = cp.boolvar(name=f"below_{i}_{j}")
                above = cp.boolvar(name=f"above_{i}_{j}")
                model += below.implies(
                    bottom[i] + vertical[i] + sep <= bottom[j]
                )
                model += above.implies(
                    bottom[j] + vertical[j] + sep <= bottom[i]
                )
                directions.extend([below, above])

            if not directions:
                model += (0 == 1)
            elif len(directions) == 1:
                model += directions[0]
            else:
                model += cp.sum(directions) >= 1

    def extractor():
        left_values = [left[i].value() for i in range(n)]
        bottom_values = [bottom[i].value() for i in range(n)]
        rotated_values = rotated.value().tolist()

        horizontal_values = [
            widths[i] + (lengths[i] - widths[i]) * int(rotated_values[i])
            for i in range(n)
        ]
        vertical_values = [
            lengths[i] + (widths[i] - lengths[i]) * int(rotated_values[i])
            for i in range(n)
        ]

        return {
            "left": left_values,
            "right": [
                left_values[i] + horizontal_values[i] for i in range(n)
            ],
            "top": [
                bottom_values[i] + vertical_values[i] for i in range(n)
            ],
            "bottom": bottom_values,
        }

    return model, extractor