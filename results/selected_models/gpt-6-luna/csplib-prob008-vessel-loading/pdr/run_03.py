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

    # Each container is either in its given orientation or rotated by 90 degrees.
    placed_width = [
        width[i] + rotated[i] * (length[i] - width[i])
        for i in range(n_containers)
    ]
    placed_length = [
        length[i] + rotated[i] * (width[i] - length[i])
        for i in range(n_containers)
    ]

    for i in range(n_containers):
        model += left[i] + placed_width[i] <= deck_width
        model += bottom[i] + placed_length[i] <= deck_length

    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            sep = separation[classes[i] - 1][classes[j] - 1]
            i_left_of_j = cp.boolvar(name=f"left_of_{i}_{j}")
            j_left_of_i = cp.boolvar(name=f"left_of_{j}_{i}")
            i_below_j = cp.boolvar(name=f"below_{i}_{j}")
            j_below_i = cp.boolvar(name=f"below_{j}_{i}")

            model += i_left_of_j.implies(
                left[i] + placed_width[i] + sep <= left[j]
            )
            model += j_left_of_i.implies(
                left[j] + placed_width[j] + sep <= left[i]
            )
            model += i_below_j.implies(
                bottom[i] + placed_length[i] + sep <= bottom[j]
            )
            model += j_below_i.implies(
                bottom[j] + placed_length[j] + sep <= bottom[i]
            )
            model += (
                i_left_of_j + j_left_of_i + i_below_j + j_below_i >= 1
            )

    def extractor():
        left_values = left.value().tolist()
        bottom_values = bottom.value().tolist()
        rotated_values = rotated.value().tolist()

        right_values = []
        top_values = []
        for i in range(n_containers):
            if rotated_values[i]:
                w_i, l_i = length[i], width[i]
            else:
                w_i, l_i = width[i], length[i]
            right_values.append(left_values[i] + w_i)
            top_values.append(bottom_values[i] + l_i)

        return {
            "left": left_values,
            "right": right_values,
            "top": top_values,
            "bottom": bottom_values,
        }

    return model, extractor