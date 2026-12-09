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
    top = cp.intvar(0, deck_length, shape=n_containers, name="top")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    min_ext = [min(width[i], length[i]) for i in range(n_containers)]

    for i in range(n_containers):
        model += (left[i] <= deck_width - min_ext[i])
        model += (right[i] >= min_ext[i])
        model += (bottom[i] <= deck_length - min_ext[i])
        model += (top[i] >= min_ext[i])

    for i in range(n_containers):
        if width[i] == length[i]:
            model += (right[i] - left[i] == width[i])
            model += (top[i] - bottom[i] == length[i])
        else:
            rot = cp.boolvar(name=f"rot{i}")
            model += (right[i] - left[i] == width[i] + (length[i] - width[i]) * rot)
            model += (top[i] - bottom[i] == length[i] + (width[i] - length[i]) * rot)

    all_zero_sep = all(separation[a][b] == 0
                       for a in range(len(separation))
                       for b in range(len(separation[a])))
    if all_zero_sep and n_containers > 0:
        model += cp.Cumulative(
            start=left,
            duration=[right[i] - left[i] for i in range(n_containers)],
            end=right,
            demand=[top[i] - bottom[i] for i in range(n_containers)],
            capacity=deck_length,
        )

    for x, y in all_pairs(range(n_containers)):
        c1, c2 = classes[x], classes[y]
        sep = separation[c1 - 1][c2 - 1]
        opts = []
        if min_ext[x] + min_ext[y] + sep <= deck_width:
            opts.append(right[x] + sep <= left[y])
            opts.append(left[x] >= right[y] + sep)
        if min_ext[x] + min_ext[y] + sep <= deck_length:
            opts.append(top[x] + sep <= bottom[y])
            opts.append(bottom[x] >= top[y] + sep)
        if len(opts) == 0:
            model += cp.BoolVal(False)
        elif len(opts) == 1:
            model += opts[0]
        else:
            b = cp.boolvar(shape=len(opts))
            for k, c in enumerate(opts):
                model += (b[k].implies(c))
            model += (cp.sum(b) >= 1)

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor