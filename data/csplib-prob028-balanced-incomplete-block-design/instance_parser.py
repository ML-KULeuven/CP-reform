"""Parser of the Essence instance files (.param) of this problem."""
import re


def parse_essence_content(content):
    """Parses raw Essence string content into a dictionary."""

    # Helper to extract values associated with 'letting <name> be <value>'
    def get_letting(name):
        pattern = fr"letting\s+{name}\s+be\s+([\d]+)"
        match = re.search(pattern, content)
        return int(match.group(1).strip()) if match else None

    # Parse Parameters
    v = get_letting("v")
    k = get_letting("k")
    l = get_letting("lambda")

    # Calculate derived parameters based on problem.essence formulas
    # b = (lambda * v * (v - 1)) / (k * (k - 1))
    # r = (lambda * (v - 1)) / (k - 1)
    
    if None in [v, k, l]:
        return None

    b = (l * v * (v - 1)) // (k * (k - 1))
    r = (l * (v - 1)) // (k - 1)

    return {
        "v": v,
        "b": b,
        "r": r,
        "k": k,
        "l": l
    }
