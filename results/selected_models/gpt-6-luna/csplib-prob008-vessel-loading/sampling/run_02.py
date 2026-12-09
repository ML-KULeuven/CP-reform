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

    # rot[i] == 0: width runs across the deck, length along it.
    # rot[i] == 1: the container is rotated by 90 degrees.
    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")
    rot = cp.boolvar(shape=n_containers, name="rot")

    container_width = [
        width[i] + (length[i] - width[i]) * rot[i]
        for i in range(n_containers)
    ]
    container_length = [
        length[i] + (width[i] - length[i]) * rot[i]
        for i in range(n_containers)
    ]

    for i in range(n_containers):
        model += left[i] + container_width[i] <= deck_width
        model += bottom[i] + container_length[i] <= deck_length

    # For each pair, select at least one separating direction.
    separators = {}
    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            sep = separation[classes[i] - 1][classes[j] - 1]
            directions = cp.boolvar(shape=4, name=f"sep_{i}_{j}")
            separators[i, j] = directions

            right_i = left[i] + container_width[i]
            right_j = left[j] + container_width[j]
            top_i = bottom[i] + container_length[i]
            top_j = bottom[j] + container_length[j]

            model += directions[0].implies(right_i + sep <= left[j])
            model += directions[1].implies(right_j + sep <= left[i])
            model += directions[2].implies(top_i + sep <= bottom[j])
            model += directions[3].implies(top_j + sep <= bottom[i])
            model += cp.sum(directions) >= 1

    def extractor():
        left_values = [int(v) for v in left.value().tolist()]
        bottom_values = [int(v) for v in bottom.value().tolist()]
        rot_values = [int(v) for v in rot.value().tolist()]

        right_values = []
        top_values = []
        for i in range(n_containers):
            if rot_values[i]:
                wi, li = length[i], width[i]
            else:
                wi, li = width[i], length[i]
            right_values.append(left_values[i] + wi)
            top_values.append(bottom_values[i] + li)

        return {
            "left": left_values,
            "right": right_values,
            "top": top_values,
            "bottom": bottom_values,
        }

    return model, extractor