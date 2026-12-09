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

    left = []
    bottom = []
    rotated = []
    oriented_width = []
    oriented_length = []

    for i in range(n_containers):
        # At least this much width/length is occupied in every orientation.
        min_side = min(width[i], length[i])
        x = cp.intvar(0, deck_width - min_side, name=f"left_{i}")
        y = cp.intvar(0, deck_length - min_side, name=f"bottom_{i}")

        left.append(x)
        bottom.append(y)

        if width[i] == length[i]:
            # Orientation has no effect for a square container.
            rotated.append(None)
            oriented_width.append(width[i])
            oriented_length.append(length[i])
        else:
            rot = cp.boolvar(name=f"rotated_{i}")
            rotated.append(rot)
            oriented_width.append(width[i] + (length[i] - width[i]) * rot)
            oriented_length.append(length[i] + (width[i] - length[i]) * rot)

        model += x + oriented_width[i] <= deck_width
        model += y + oriented_length[i] <= deck_length

    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            sep = separation[classes[i] - 1][classes[j] - 1]
            direction = cp.boolvar(shape=4, name=f"dir_{i}_{j}")

            model += (
                direction[0].implies(left[i] + oriented_width[i] + sep <= left[j])
            )
            model += (
                direction[1].implies(left[j] + oriented_width[j] + sep <= left[i])
            )
            model += (
                direction[2].implies(bottom[i] + oriented_length[i] + sep <= bottom[j])
            )
            model += (
                direction[3].implies(bottom[j] + oriented_length[j] + sep <= bottom[i])
            )
            model += cp.any(direction)

    def extractor():
        left_values = [left[i].value() for i in range(n_containers)]
        bottom_values = [bottom[i].value() for i in range(n_containers)]

        right_values = []
        top_values = []
        for i in range(n_containers):
            if rotated[i] is None:
                w_i, h_i = width[i], length[i]
            elif rotated[i].value():
                w_i, h_i = length[i], width[i]
            else:
                w_i, h_i = width[i], length[i]

            right_values.append(left_values[i] + w_i)
            top_values.append(bottom_values[i] + h_i)

        return {
            "left": left_values,
            "right": right_values,
            "top": top_values,
            "bottom": bottom_values,
        }

    return model, extractor