import cpmpy as cp


def build_model(data):
    # 1. Unpack parameters
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    # 2. Model
    model = cp.Model()

    # 3. Decision variables (same as baseline)
    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    right = cp.intvar(0, deck_width, shape=n_containers, name="right")
    top = cp.intvar(0, deck_length, shape=n_containers, name="top")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # 4. Orientation constraint – rotation Booleans with strengthened encoding (parent)
    rotated = cp.boolvar(shape=n_containers, name="rotated")
    for i in range(n_containers):
        w = width[i]
        l = length[i]
        # One‑way implications
        model += (~rotated[i]).implies(
            (right[i] - left[i] == w) & (top[i] - bottom[i] == l)
        )
        model += rotated[i].implies(
            (right[i] - left[i] == l) & (top[i] - bottom[i] == w)
        )
        # Strengthen with converse implications for non‑square containers
        if w != l:
            model += ((right[i] - left[i] == w) & (top[i] - bottom[i] == l)).implies(~rotated[i])
            model += ((right[i] - left[i] == l) & (top[i] - bottom[i] == w)).implies(rotated[i])

    # 5. Non‑overlap / separation – Boolean decomposition (parent)
    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            sep = separation[classes[i] - 1][classes[j] - 1]

            left_bool = cp.boolvar(name=f"l_{i}_{j}")
            right_bool = cp.boolvar(name=f"r_{i}_{j}")
            down_bool = cp.boolvar(name=f"d_{i}_{j}")
            up_bool = cp.boolvar(name=f"u_{i}_{j}")

            model += left_bool.implies(right[i] + sep <= left[j])
            model += right_bool.implies(right[j] + sep <= left[i])
            model += down_bool.implies(top[i] + sep <= bottom[j])
            model += up_bool.implies(top[j] + sep <= bottom[i])
            model += left_bool + right_bool + down_bool + up_bool >= 1

    # 6. Symmetry breaking – strengthen ordering for identical containers (strict bottom)
    for i in range(n_containers):
        for j in range(i + 1, n_containers):
            if (width[i] == width[j] and length[i] == length[j]
                    and classes[i] == classes[j]):
                # Lexicographic order on (left, bottom) with strict bottom
                model += (left[i] < left[j]) | ((left[i] == left[j]) & (bottom[i] < bottom[j]))

    # 7. Extractor (same interface)
    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor