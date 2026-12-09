import cpmpy as cp
import numpy as np
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    width = np.array(data["width"])
    length = np.array(data["length"])
    classes = np.array(data["classes"])
    separation = data["separation"]

    model = cp.Model()

    # per‑container min/max dimensions (scalar integers)
    min_dim = [int(m) for m in np.minimum(width, length)]
    max_dim = [int(m) for m in np.maximum(width, length)]

    # ---- decision variables (compact: left, bottom, orient) ----
    orient = cp.boolvar(shape=n, name="orient")                     # 0 = width along x
    left   = [cp.intvar(0, deck_width,  name=f"left_{i}")   for i in range(n)]
    bottom = [cp.intvar(0, deck_length, name=f"bottom_{i}") for i in range(n)]

    # ---- derived expressions (right, top, spans) ----
    x_span = [None] * n
    y_span = [None] * n
    right  = [None] * n
    top    = [None] * n
    for i in range(n):
        w = int(width[i])
        l = int(length[i])
        x_span[i] = orient[i] * l + (1 - orient[i]) * w
        y_span[i] = orient[i] * w + (1 - orient[i]) * l
        right[i] = left[i] + x_span[i]
        top[i]   = bottom[i] + y_span[i]

    # ---- root‑level symmetry breaks (translation + orientation) ----
    model += left[0] == 0
    model += bottom[0] == 0
    model += orient[0] == 0

    # ---- REDUNDANT extent inequalities (strengthen bound propagation) ----
    for i in range(n):
        model += right[i] - left[i] >= min_dim[i]
        model += right[i] - left[i] <= max_dim[i]
        model += top[i] - bottom[i] >= min_dim[i]
        model += top[i] - bottom[i] <= max_dim[i]

    # ---- explicit within‑deck constraints (required for correctness) ----
    for i in range(n):
        model += right[i] <= deck_width
        model += top[i]   <= deck_length

    # ---- dual cumulative constraints (global resource‑profile pruning) ----
    model += cp.Cumulative(
        start=cp.cpm_array(left),
        duration=cp.cpm_array(x_span),
        end=cp.cpm_array(right),
        demand=cp.cpm_array(y_span),
        capacity=int(deck_length)
    )
    model += cp.Cumulative(
        start=cp.cpm_array(bottom),
        duration=cp.cpm_array(y_span),
        end=cp.cpm_array(top),
        demand=cp.cpm_array(x_span),
        capacity=int(deck_width)
    )

    # ---- global area constraint (redundant, cheap) ----
    total_area = sum(int(width[i]) * int(length[i]) for i in range(n))
    model += total_area <= deck_width * deck_length

    # ---- separation constraints (identical to baseline) ----
    for i, j in all_pairs(range(n)):
        c1, c2 = classes[i], classes[j]
        d = separation[c1 - 1][c2 - 1]
        model += (
            (right[i] + d <= left[j]) |
            (left[i] >= right[j] + d) |
            (top[i] + d <= bottom[j]) |
            (bottom[i] >= top[j] + d)
        )

    # ---- symmetry breaking for identical containers (left then orient, NO bottom) ----
    groups = {}
    for idx, (w, l, c) in enumerate(zip(width, length, classes)):
        key = (int(w), int(l), int(c))
        groups.setdefault(key, []).append(idx)

    for idxs in groups.values():
        for a, b in zip(idxs[:-1], idxs[1:]):
            model += left[a] <= left[b]
            model += (left[a] == left[b]).implies(orient[a] <= orient[b])

    # ---- extractor (computes right/top from solved values) ----
    def extractor():
        orient_val = orient.value()
        left_val   = [v.value() for v in left]
        bottom_val = [v.value() for v in bottom]
        right_out = []
        top_out   = []
        for i in range(n):
            if orient_val[i] == 0:
                rx = left_val[i] + int(width[i])
                ty = bottom_val[i] + int(length[i])
            else:
                rx = left_val[i] + int(length[i])
                ty = bottom_val[i] + int(width[i])
            right_out.append(rx)
            top_out.append(ty)
        return {
            "left":   left_val,
            "right":  right_out,
            "top":    top_out,
            "bottom": bottom_val,
        }

    return model, extractor