import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    dw = data["deck_width"]
    dh = data["deck_length"]
    n = data["n_containers"]
    widths = data["width"]
    lengths = data["length"]
    classes = data["classes"]
    sep = data["separation"]

    model = cp.Model()

    # decision variables: bottom‑left corner and orientation
    x = cp.intvar(0, dw, shape=n, name="x")   # left coordinate
    y = cp.intvar(0, dh, shape=n, name="y")   # bottom coordinate
    rot = cp.boolvar(shape=n, name="rot")      # 0: width horizontal, 1: length horizontal

    # effective dimensions (linear in rot and constants)
    w_eff = rot * (cp.cpm_array(lengths) - cp.cpm_array(widths)) + cp.cpm_array(widths)
    h_eff = rot * (cp.cpm_array(widths) - cp.cpm_array(lengths)) + cp.cpm_array(lengths)

    # fit on deck
    for i in range(n):
        model += (x[i] + w_eff[i] <= dw)
        model += (y[i] + h_eff[i] <= dh)

    # non‑overlap and separation constraints
    for i, j in all_pairs(range(n)):
        s = sep[classes[i]-1][classes[j]-1]
        model += (
            (x[i] + w_eff[i] + s <= x[j]) |
            (x[j] + w_eff[j] + s <= x[i]) |
            (y[i] + h_eff[i] + s <= y[j]) |
            (y[j] + h_eff[j] + s <= y[i])
        )

    def extractor():
        xv = x.value().tolist()
        yv = y.value().tolist()
        ov = rot.value().tolist()
        left = xv
        bottom = yv
        right = [xv[i] + (lengths[i] if ov[i] else widths[i]) for i in range(n)]
        top   = [yv[i] + (widths[i]  if ov[i] else lengths[i]) for i in range(n)]
        return {"left": left, "right": right, "top": top, "bottom": bottom}

    return model, extractor