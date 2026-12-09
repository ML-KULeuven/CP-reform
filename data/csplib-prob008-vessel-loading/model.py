import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    --- Problem description ---
    Supply vessels transport containers from site to site. The deck area is rectangular.
    Containers are cuboid and laid out in a single layer. All containers are positioned
    parallel to the sides of the deck. The contents of the containers determine their
    class. Certain classes of containers must be separated by minimum distances either
    along the deck or across the deck.

    The vessel loading decision problem is to determine whether a given set of containers
    can be positioned on a given deck, without overlapping, and without violating any of
    the separation constraints.

    --- JSON solution format ---
    key: "left", "right", "top", "bottom"
    value: Lists of integers (length = n_containers) describing the container positions.
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "deck_width": int,        // Width of the deck
        "deck_length": int,       // Length of the deck
        "n_containers": int,      // Number of containers
        "width": [int],           // Widths of containers
        "length": [int],          // Lengths of containers
        "classes": [int],         // Classes of containers (1-based)
        "separation": [[int]]     // Separation distances between classes
    }

    -----------------------------------------
    Builds the vessel loading model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
    """
    # 1. Unpack parameters
    deck_width = data["deck_width"]
    deck_length = data["deck_length"]
    n_containers = data["n_containers"]
    width = data["width"]
    length = data["length"]
    classes = data["classes"]
    separation = data["separation"]

    # 2. Create the model
    model = cp.Model()

    # 3. Decision Variables
    left = cp.intvar(0, deck_width, shape=n_containers, name="left")
    right = cp.intvar(0, deck_width, shape=n_containers, name="right")
    top = cp.intvar(0, deck_length, shape=n_containers, name="top")
    bottom = cp.intvar(0, deck_length, shape=n_containers, name="bottom")

    # Set shape of containers
    for i in range(n_containers):
        model += ((right[i] - left[i] == width[i]) & (top[i] - bottom[i] == length[i])) | (
            (right[i] - left[i] == length[i]) & (top[i] - bottom[i] == width[i])
        )

    # No overlap between containers
    for x, y in all_pairs(range(n_containers)):
        c1, c2 = classes[x], classes[y]
        sep = separation[c1 - 1][c2 - 1]
        model += (
                (right[x] + sep <= left[y]) |  # x at least sep left of y or
                (left[x] >= right[y] + sep) |  # x at least sep right of y or
                (top[x] + sep <= bottom[y]) |  # x at least sep under y or
                (bottom[x] >= top[y] + sep)  # x at least sep above y
        )

    def extractor():
        return {
            "left": left.value().tolist(),
            "right": right.value().tolist(),
            "top": top.value().tolist(),
            "bottom": bottom.value().tolist(),
        }

    return model, extractor
