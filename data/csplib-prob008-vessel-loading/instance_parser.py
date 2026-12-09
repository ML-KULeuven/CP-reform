"""Parser of the Essence instance files (.param) of this problem."""
import re


def parse_essence_content(content):
    """Parses raw Essence string content into the Vessel Loading dictionary."""

    # Helper to extract values: 'letting <name> be <value>'
    def get_letting(name):
        # The regex looks for "letting name be value"
        # It stops at the next "letting" or end of string (\Z)
        pattern = fr"letting\s+{name}\s+be\s+([\s\S]*?)(?=\nletting|\Z)"
        match = re.search(pattern, content)
        return match.group(1).strip() if match else None

    # 1. Parse Scalars
    # We default to 0 to prevent crashes, but these are required by the model
    deck_width = int(get_letting("deck_width") or 0)
    deck_length = int(get_letting("deck_length") or 0)
    n_containers = int(get_letting("n_containers") or 0)
    n_classes = int(get_letting("n_classes") or 0)

    # 2. Parse Simple Functions (Index --> Value)
    # Used for: width, length, class
    def parse_simple_map(raw_str):
        if not raw_str: return {}
        # Matches patterns like: 1 --> 4, 2 --> 6
        pairs = re.findall(r'(\d+)\s*-->\s*(\d+)', raw_str)
        return {int(k): int(v) for k, v in pairs}

    width_map = parse_simple_map(get_letting("width"))
    length_map = parse_simple_map(get_letting("length"))
    class_map = parse_simple_map(get_letting("class"))

    # 3. Parse Separation Function ({ClassA, ClassB} --> Distance)
    # Essence format: function({1, 9} --> 7, {10, 12} --> 90)
    separation_raw = get_letting("separation")
    separation_constraints = []
    if separation_raw:
        # Regex captures: {1, 9} --> 7
        sep_pairs = re.findall(r'\{(\d+)\s*,\s*(\d+)\}\s*-->\s*(\d+)', separation_raw)
        separation_constraints = [(int(c1), int(c2), int(dist)) for c1, c2, dist in sep_pairs]

    # 4. Construct Output Structures

    # Lists of size n_containers (converted from 1-based map keys to 0-based list indices)
    width_list = [0] * n_containers
    length_list = [0] * n_containers
    classes_list = [0] * n_containers

    for i in range(1, n_containers + 1):
        width_list[i - 1] = width_map.get(i, 0)
        length_list[i - 1] = length_map.get(i, 0)
        # We keep the class ID exactly as is (1-based) because the CPMPy model
        # does `separation[c1 - 1]`, expecting c1 to be 1-based.
        classes_list[i - 1] = class_map.get(i, 0)

    # Separation Matrix: Size [n_classes][n_classes]
    # We initialize with 0. The matrix indices are 0-based, representing classes 1..N
    separation_matrix = [[0] * n_classes for _ in range(n_classes)]

    for c1, c2, dist in separation_constraints:
        # Convert 1-based class IDs to 0-based matrix indices
        idx1, idx2 = c1 - 1, c2 - 1

        # Apply symmetry (distance between A and B is same as B and A)
        if 0 <= idx1 < n_classes and 0 <= idx2 < n_classes:
            separation_matrix[idx1][idx2] = dist
            separation_matrix[idx2][idx1] = dist

    return {
        "deck_width": deck_width,
        "deck_length": deck_length,
        "n_containers": n_containers,
        "width": width_list,
        "length": length_list,
        "classes": classes_list,
        "separation": separation_matrix
    }
