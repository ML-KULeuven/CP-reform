import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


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
    right = cp.intvar(0, deck_width, shape=n_containers, name="right")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")
    top = cp.intvar(0, deck_length, shape=n_containers, name="top")

    rotated = cp.boolvar(shape=n_containers, name="rotated")

    for i in range(n_containers):
        model += right[i] - left[i] == width[i] + (length[i] - width[i]) * rotated[i]
        model += top[i] - bottom[i] == length[i] + (width[i] - length[i]) * rotated[i]

    for x, y in all_pairs(range(n_containers)):
        sep = separation[classes[x] - 1][classes[y] - 1]

        x_left_of_y = cp.boolvar(name=f"x_left_of_y_{x}_{y}")
        y_left_of_x = cp.boolvar(name=f"y_left_of_x_{x}_{y}")
        x_below_y = cp.boolvar(name=f"x_below_y_{x}_{y}")
        y_below_x = cp.boolvar(name=f"y_below_x_{x}_{y}")

        model += x_left_of_y.implies(right[x] + sep <= left[y])
        model += y_left_of_x.implies(right[y] + sep <= left[x])
        model += x_below_y.implies(top[x] + sep <= bottom[y])
        model += y_below_x.implies(top[y] + sep <= bottom[x])
        model += x_left_of_y + y_left_of_x + x_below_y + y_below_x >= 1

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor