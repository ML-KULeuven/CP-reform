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

    # rot[i] == 1: width is horizontal and length is vertical.
    # rot[i] == 0: the container is rotated.
    rot = cp.boolvar(shape=n_containers, name="rot")
    x = cp.intvar(0, deck_width, shape=n_containers, name="x")
    y = cp.intvar(0, deck_length, shape=n_containers, name="y")

    w = [length[i] + (width[i] - length[i]) * rot[i]
         for i in range(n_containers)]
    h = [width[i] + (length[i] - width[i]) * rot[i]
         for i in range(n_containers)]

    for i in range(n_containers):
        model += x[i] + w[i] <= deck_width
        model += y[i] + h[i] <= deck_length

    # One set of four direction literals for each unordered pair.
    direction = {}
    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            sep = separation[classes[i] - 1][classes[j] - 1]
            d = cp.boolvar(shape=4, name=f"dir_{i}_{j}")
            direction[i, j] = d

            model += d[0].implies(x[i] + w[i] + sep <= x[j])
            model += d[1].implies(x[j] + w[j] + sep <= x[i])
            model += d[2].implies(y[i] + h[i] + sep <= y[j])
            model += d[3].implies(y[j] + h[j] + sep <= y[i])
            model += cp.sum(d) >= 1

    def extractor():
        xv = x.value().tolist()
        yv = y.value().tolist()
        rv = rot.value().tolist()

        left = []
        right = []
        bottom = []
        top = []
        for i in range(n_containers):
            wi = width[i] if rv[i] else length[i]
            hi = length[i] if rv[i] else width[i]
            left.append(int(xv[i]))
            right.append(int(xv[i] + wi))
            bottom.append(int(yv[i]))
            top.append(int(yv[i] + hi))

        return {
            "left": left,
            "right": right,
            "top": top,
            "bottom": bottom,
        }

    return model, extractor