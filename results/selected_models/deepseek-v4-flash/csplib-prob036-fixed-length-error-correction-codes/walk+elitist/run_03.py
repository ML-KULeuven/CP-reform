import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    --- Problem description ---
    Construct a set of codewords over a finite alphabet such that the pairwise
    distance between any two codewords is at least a given minimum distance.

    --- JSON solution format ---
    key: "code"
    value: A list of codewords; each codeword is a list of integers (0-based).
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "nbCharacter": int,
        "maxDist": int,
        "codeWordLength": int,
        "numOfCodeWords": int,
        "minDist": int,
        "dist": [[int]]
    }

    -----------------------------------------
    Builds the fixed-length error correction codes model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision Variables
    # code[i, j] is the character at position j of codeword i
    # Domain: 0..nbCharacter-1
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Convert dist_matrix to CPMpy array for indexing
    dist = cp.cpm_array(dist_matrix)

    # Constraints
    # Pairwise distance between all unique pairs of codewords must be >= minDist
    for row1, row2 in all_pairs(code):
        # Sum over positions using the distance matrix
        pair_dist = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        model += (pair_dist >= minDist)

    # ----- Symmetry breaking -----
    # Column symmetry: first row entries non-decreasing across positions
    # This breaks column permutations without adding heavy lexicographic constraints.
    for k in range(codeWordLength - 1):
        model += (code[0, k] <= code[0, k + 1])

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor