import cpmpy as cp


def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")
    rotated = cp.boolvar(shape=n_containers, name="rotated")

    # The right/top edges are derived, rather than independent variables.
    right = [
        left[i] + width[i] + rotated[i] * (length[i] - width[i])
        for i in range(n_containers)
    ]
    top = [
        bottom[i] + length[i] + rotated[i] * (width[i] - length[i])
        for i in range(n_containers)
    ]

    for i in range(n_containers):
        model += (right[i] >= 0) & (right[i] <= deck_width)
        model += (top[i] >= 0) & (top[i] <= deck_length)

        # Rotation does not change the dimensions of a square container.
        if width[i] == length[i]:
            model += rotated[i] == 0

    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            sep = separation[classes[i] - 1][classes[j] - 1]
            direction = cp.boolvar(shape=4, name=f"direction_{i}_{j}")

            model += direction[0].implies(right[i] + sep <= left[j])
            model += direction[1].implies(right[j] + sep <= left[i])
            model += direction[2].implies(top[i] + sep <= bottom[j])
            model += direction[3].implies(top[j] + sep <= bottom[i])
            model += cp.any(direction)

    def extractor():
        left_values = left.value().tolist()
        bottom_values = bottom.value().tolist()
        rotated_values = rotated.value().tolist()

        right_values = [
            left_values[i] + (
                length[i] if rotated_values[i] else width[i]
            )
            for i in range(n_containers)
        ]
        top_values = [
            bottom_values[i] + (
                width[i] if rotated_values[i] else length[i]
            )
            for i in range(n_containers)
        ]

        return {
            "left": left_values,
            "right": right_values,
            "top": top_values,
            "bottom": bottom_values,
        }

    return model, extractor