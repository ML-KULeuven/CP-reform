"""Parser of the Essence instance files (.param) of this problem."""
import re


def parse_essence_content(content):
    """Parses raw Essence string content into a dictionary."""

    # Helper to extract values associated with 'letting <name> be <value>'
    def get_letting(name):
        pattern = fr"letting\s+{name}\s+be\s+([\s\S]*?)(?=\n\s*letting|\Z)"
        match = re.search(pattern, content)
        return match.group(1).strip() if match else None

    # Parse Scalars
    n_flights = int(get_letting("n_flights"))
    n_planes = int(get_letting("n_planes"))
    maint_freq = int(get_letting("maint_freq"))

    # Parse relations (relation of tuple * tuple)
    def parse_relation(raw_str):
        if not raw_str: return []
        tuples = re.findall(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)', raw_str)
        return [[int(t1), int(t2)] for t1, t2 in tuples]

    network = parse_relation(get_letting("network"))
    can_fly = parse_relation(get_letting("can_fly"))

    # Parse carry_in (function Plane --> Flight)
    carry_in_raw = get_letting("carry_in")
    carry_in = [0] * n_planes
    if carry_in_raw:
        pairs = re.findall(r'(\d+)\s*-->\s*(\d+)', carry_in_raw)
        for p, f in pairs:
            carry_in[int(p) - 1] = int(f)

    # Parse maint (set of Flight)
    maint_raw = get_letting("maint")
    maint = []
    if maint_raw:
        maint = [int(x) for x in re.findall(r'\d+', maint_raw)]

    return {
        "n_flights": n_flights,
        "n_planes": n_planes,
        "maint_freq": maint_freq,
        "network": network,
        "can_fly": can_fly,
        "carry_in": carry_in,
        "maint": maint
    }
