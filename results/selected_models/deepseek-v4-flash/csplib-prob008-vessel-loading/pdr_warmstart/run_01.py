import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Builds the vessel loading model using a bottom‑left corner + orientation viewpoint.
    Returns a (model, extractor) tuple.
    """
    # --- Unpack data ---
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    width = np.array(data["width"])
    length = np.array(data["length"])
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # --- Decision variables ---
    # bottom‑left corner coordinates
    x = cp.intvar(0, deck_width, shape=n, name="x")
    y = cp.intvar(0, deck_length, shape=n, name="y")
    # orientation: 0 = original (width along x, length along y), 1 = rotated
    orient = cp.boolvar(shape=n, name="orient")

    # Effective dimensions after rotation (linear expressions with Boolean)
    effective_width  = (1 - orient) * width + orient * length
    effective_length = (1 - orient) * length + orient * width

    # --- Constraints ---
    # Fit inside deck
    model += (x + effective_width  <= deck_width)
    model += (y + effective_length <= deck_length)

    # No overlap and class‑based separation
    for i in range(n):
        for j in range(i + 1, n):
            sep = separation[classes[i] - 1][classes[j] - 1]
            model += (
                (x[i] + effective_width[i]  + sep <= x[j]) |
                (x[j] + effective_width[j]  + sep <= x[i]) |
                (y[i] + effective_length[i] + sep <= y[j]) |
                (y[j] + effective_length[j] + sep <= y[i])
            )

    # --- Extractor: maps solved variables to required JSON format ---
    def extractor():
        left   = [ xi.value() for xi in x ]
        bottom = [ yi.value() for yi in y ]
        right  = [ xi.value() + (width[i] if orient[i].value() == 0 else length[i])
                   for i, xi in enumerate(x) ]
        top    = [ yi.value() + (length[i] if orient[i].value() == 0 else width[i])
                   for i, yi in enumerate(y) ]
        return {
            "left":   left,
            "right":  right,
            "top":    top,
            "bottom": bottom
        }

    return model, extractor