import cpmpy as cp
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Build a CPMpy model for the vessel loading problem.

    Returns (model, extractor) where extractor() returns a dict with keys
    "left", "right", "top", "bottom" (lists of ints).
    """
    # ----- 1. Unpack data -----
    W = data["deck_width"]
    L = data["deck_length"]
    n = data["n_containers"]
    widths = data["width"]
    lengths = data["length"]
    classes = data["classes"]
    sep = data["separation"]   # list of lists of ints

    # ----- 2. Variables -----
    # bottom-left coordinates
    x = cp.intvar(0, W, shape=n, name="x")
    y = cp.intvar(0, L, shape=n, name="y")
    # orientation: 0 = width along x, 1 = length along x
    o = cp.boolvar(shape=n, name="orient")

    model = cp.Model()

    # ----- 3. Container dimensions & fit -----
    for i in range(n):
        w = widths[i]
        l = lengths[i]
        # right = x + w + o*(l-w)
        right_i = x[i] + w + o[i] * (l - w)
        # top   = y + l + o*(w-l)
        top_i   = y[i] + l + o[i] * (w - l)
        model += (right_i <= W)
        model += (top_i   <= L)

    # ----- 4. Reified non‑overlap with separation -----
    # For each unordered pair (i,j) define four boolean indicators:
    #   left[i][j] : i left of j (right_i + sep <= x_j)
    #   right[i][j]: i right of j (right_j + sep <= x_i)
    #   below[i][j]: i below j  (top_i + sep <= y_j)
    #   above[i][j]: i above j  (top_j + sep <= y_i)
    # Then enforce: left[i][j] + right[i][j] + below[i][j] + above[i][j] >= 1

    # Use dictionaries indexed by (i,j) for clarity
    left   = {}
    right  = {}
    below  = {}
    above  = {}

    for i, j in all_pairs(range(n)):
        # Create booleans
        b_left   = cp.boolvar(name=f"left_{i}_{j}")
        b_right  = cp.boolvar(name=f"right_{i}_{j}")
        b_below  = cp.boolvar(name=f"below_{i}_{j}")
        b_above  = cp.boolvar(name=f"above_{i}_{j}")
        left[(i,j)]   = b_left
        right[(i,j)]  = b_right
        below[(i,j)]  = b_below
        above[(i,j)]  = b_above

        # Pre‑compute dimensions for i and j (as CPMpy expressions)
        wi = widths[i]; li = lengths[i]
        wj = widths[j]; lj = lengths[j]

        # Right / top for i and j
        right_i = x[i] + wi + o[i] * (li - wi)
        top_i   = y[i] + li + o[i] * (wi - li)
        right_j = x[j] + wj + o[j] * (lj - wj)
        top_j   = y[j] + lj + o[j] * (wj - lj)

        s = sep[classes[i]-1][classes[j]-1]   # symmetric? problem states separation matrix, but given as list-of-lists, assume symmetric but we index anyway

        # Implications
        model += b_left.implies( right_i + s <= x[j] )
        model += b_right.implies( right_j + s <= x[i] )
        model += b_below.implies( top_i + s <= y[j] )
        model += b_above.implies( top_j + s <= y[i] )

        # At least one direction must hold
        model += (b_left + b_right + b_below + b_above >= 1)

    # ----- 5. Extractor -----
    def extractor():
        x_val = x.value()
        y_val = y.value()
        o_val = o.value().astype(int)

        left_list   = x_val.tolist()
        bottom_list = y_val.tolist()
        right_list, top_list = [], []
        for i in range(n):
            w = widths[i]; l = lengths[i]
            ri = x_val[i] + w + o_val[i] * (l - w)
            ti = y_val[i] + l + o_val[i] * (w - l)
            right_list.append(int(ri))
            top_list.append(int(ti))

        return {
            "left": left_list,
            "right": right_list,
            "top": top_list,
            "bottom": bottom_list
        }

    return model, extractor