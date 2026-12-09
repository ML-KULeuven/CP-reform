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
    nbCharacter = int(get_letting("nbCharacter"))
    maxDist = int(get_letting("maxDist"))
    codeWordLength = int(get_letting("codeWordLength"))
    numOfCodeWords = int(get_letting("numOfCodeWords"))
    minDist = int(get_letting("minDist"))

    # Parse dist (function (Character, Character) --> int)
    dist_raw = get_letting("dist")
    dist_matrix = [[0] * nbCharacter for _ in range(nbCharacter)]
    if dist_raw:
        # Find all tuples ((c1, c2) --> val)
        pairs = re.findall(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*-->\s*(\d+)', dist_raw)
        for c1, c2, val in pairs:
            dist_matrix[int(c1) - 1][int(c2) - 1] = int(val)

    return {
        "nbCharacter": nbCharacter,
        "maxDist": maxDist,
        "codeWordLength": codeWordLength,
        "numOfCodeWords": numOfCodeWords,
        "minDist": minDist,
        "dist": dist_matrix
    }
