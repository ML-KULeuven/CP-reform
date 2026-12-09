"""Parser of the Essence instance files (.param) of this problem."""
import re


def parse_essence_content(content):
    """Parses raw Essence string content into a dictionary."""

    # Helper to extract values associated with 'letting <name> be <value>'
    def get_letting(name):
        pattern = fr"letting\s+{name}\s+be\s+([\s\S]*?)(?=\nletting|\Z)"
        match = re.search(pattern, content)
        return match.group(1).strip() if match else None

    # 1. Parse Scalars
    n_classes = int(get_letting("n_classes"))
    n_options = int(get_letting("n_options"))

    # 2. Parse Functions (1 --> Val) using Regex to handle newlines
    # Returns a dictionary {index: value}
    def parse_function(raw_str):
        pairs = re.findall(r'(\d+)\s*-->\s*(\d+)', raw_str)
        return {int(k): int(v) for k, v in pairs}

    qty_map = parse_function(get_letting("quantity"))
    maxcars_map = parse_function(get_letting("maxcars"))
    blksize_map = parse_function(get_letting("blksize_delta"))

    # 3. Parse Relation (tuples)
    # Returns list of tuples [(1,1), (1,2)...]
    usage_raw = get_letting("usage")
    usage_tuples = re.findall(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)', usage_raw)
    usage_tuples = [(int(c), int(o)) for c, o in usage_tuples]

    # 4. Construct Output Structures (Converting 1-based keys to 0-based lists)

    # 'demand': array of size n_classes
    demand = [0] * n_classes
    for c_idx, val in qty_map.items():
        demand[c_idx - 1] = val

    # 'at_most' and 'per_slots': arrays of size n_options
    at_most = [0] * n_options
    per_slots = [0] * n_options

    for o_idx, val in maxcars_map.items():
        at_most[o_idx - 1] = val

    for o_idx, val in blksize_map.items():
        per_slots[o_idx - 1] = val

    # 'requires': Matrix of size [n_classes][n_options]
    requires = [[0] * n_options for _ in range(n_classes)]
    for c_idx, o_idx in usage_tuples:
        requires[c_idx - 1][o_idx - 1] = 1

    return {
        "at_most": at_most,
        "per_slots": per_slots,
        "demand": demand,
        "requires": requires
    }
