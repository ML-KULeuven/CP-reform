import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Vessel loading with orientation booleans and compact separation encoding
    that only defines variables for i<j.
    """
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n = data["n_containers"]
    widths = data["width"]
    lengths = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    model = cp.Model()

    # --- Decision variables: positions ---
    left   = cp.intvar(0, deck_width,  shape=n, name="left")
    right  = cp.intvar(0, deck_width,  shape=n, name="right")
    bottom = cp.intvar(0, deck_length, shape=n, name="bottom")
    top    = cp.intvar(0, deck_length, shape=n, name="top")

    # --- Orientation booleans (0 = original, 1 = rotated) ---
    orient = cp.boolvar(shape=n, name="orient")

    # --- Shape constraints (linear) ---
    for i in range(n):
        w, l = widths[i], lengths[i]
        model += (right[i] - left[i] == w * (1 - orient[i]) + l * orient[i])
        model += (top[i] - bottom[i] == l * (1 - orient[i]) + w * orient[i])

    # --- Separation constraints (only i<j) ---
    # Number of unordered pairs
    num_pairs = n * (n - 1) // 2

    # Four lists of booleans, one per direction
    left_of  = cp.boolvar(shape=num_pairs, name="left_of")
    right_of = cp.boolvar(shape=num_pairs, name="right_of")
    above    = cp.boolvar(shape=num_pairs, name="above")
    below    = cp.boolvar(shape=num_pairs, name="below")

    # Mapping from (i,j) with i<j to a unique index
    pair_idx = np.full((n, n), -1, dtype=int)   # -1 means not used
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            pair_idx[i, j] = idx
            idx += 1

    for i in range(n):
        for j in range(i + 1, n):
            p = pair_idx[i, j]
            cls_i = classes[i] - 1
            cls_j = classes[j] - 1
            sep = separation[cls_i][cls_j]

            # At least one direction must hold
            model += (left_of[p] + right_of[p] + above[p] + below[p] >= 1)

            # Implications for each direction
            model += left_of[p].implies(right[i] + sep <= left[j])    # i left of j
            model += right_of[p].implies(right[j] + sep <= left[i])   # i right of j
            model += above[p].implies(top[i] + sep <= bottom[j])      # i above j
            model += below[p].implies(top[j] + sep <= bottom[i])      # i below j

    # --- Extractor ---
    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor