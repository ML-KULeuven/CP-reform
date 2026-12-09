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
    w = get_letting("w")
    g = get_letting("g")
    s = get_letting("s")

    return {
        "n_weeks": w,
        "n_groups": g,
        "group_size": s
    }
