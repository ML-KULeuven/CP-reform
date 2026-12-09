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

    orientation = cp.boolvar(shape=n_containers, name="orientation")
    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    max_extent = max(width + length, default=0)
    container_width = cp.intvar(0, max_extent, shape=n_containers, name="container_width")
    container_length = cp.intvar(0, max_extent, shape=n_containers, name="container_length")

    for i in range(n_containers):
        model += container_width[i] == width[i] + orientation[i] * (length[i] - width[i])
        model += container_length[i] == length[i] + orientation[i] * (width[i] - length[i])

        model += left[i] + container_width[i] <= deck_width
        model += bottom[i] + container_length[i] <= deck_length

        # Swapping a square container does not change its geometry.
        if width[i] == length[i]:
            model += orientation[i] == 0

    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            sep = separation[classes[i] - 1][classes[j] - 1]

            left_of = cp.boolvar(name=f"left_of_{i}_{j}")
            right_of = cp.boolvar(name=f"right_of_{i}_{j}")
            below = cp.boolvar(name=f"below_{i}_{j}")
            above = cp.boolvar(name=f"above_{i}_{j}")

            model += cp.sum([left_of, right_of, below, above]) >= 1
            model += left_of.implies(
                left[i] + container_width[i] + sep <= left[j]
            )
            model += right_of.implies(
                left[j] + container_width[j] + sep <= left[i]
            )
            model += below.implies(
                bottom[i] + container_length[i] + sep <= bottom[j]
            )
            model += above.implies(
                bottom[j] + container_length[j] + sep <= bottom[i]
            )

            same_type = (
                classes[i] == classes[j]
                and min(width[i], length[i]) == min(width[j], length[j])
                and max(width[i], length[i]) == max(width[j], length[j])
            )
            if same_type:
                model += (left[i] < left[j]) | (
                    (left[i] == left[j]) & (bottom[i] <= bottom[j])
                )

    def extractor():
        left_values = left.value().tolist()
        bottom_values = bottom.value().tolist()
        width_values = container_width.value().tolist()
        length_values = container_length.value().tolist()

        return {
            "left": left_values,
            "right": [
                left_values[i] + width_values[i]
                for i in range(n_containers)
            ],
            "top": [
                bottom_values[i] + length_values[i]
                for i in range(n_containers)
            ],
            "bottom": bottom_values,
        }

    return model, extractor