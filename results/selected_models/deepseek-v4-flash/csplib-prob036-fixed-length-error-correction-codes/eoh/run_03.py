import cpmpy as cp
import itertools
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    --- Problem description ---
    Construct a set of codewords over a finite alphabet such that the pairwise
    distance between any two codewords is at least a given minimum distance.

    --- JSON solution format ---
    key: "code"
    value: A list of codewords; each codeword is a list of integers (0-based).

    --- Input data format (JSON) ---
    {
        "nbCharacter": int,
        "maxDist": int,
        "codeWordLength": int,
        "numOfCodeWords": int,
        "minDist": int,
        "dist": [[int]]
    }
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    total_words = nbCharacter ** codeWordLength

    # ---------- Small space: word-index encoding ----------
    if total_words <= 5000:
        # Generate all possible codewords as tuples
        all_words = list(itertools.product(range(nbCharacter), repeat=codeWordLength))

        # Precompute full distance matrix
        dist = [[0] * total_words for _ in range(total_words)]
        for i in range(total_words):
            wi = all_words[i]
            for j in range(i, total_words):
                wj = all_words[j]
                d = sum(dist_matrix[wi[k]][wj[k]] for k in range(codeWordLength))
                dist[i][j] = d
                dist[j][i] = d

        # Make it a CPMpy array for 2D element indexing
        dist_2d = cp.cpm_array(dist)

        # Decision variables: integer indices of chosen codewords (symmetry breaking)
        word_idx = cp.intvar(0, total_words - 1, shape=numOfCodeWords, name="word_idx")
        model = cp.Model()

        # Symmetry breaking: non‑decreasing order
        model += cp.Increasing(word_idx)

        # Build list of all pairwise distances using 2D element
        pair_dist_exprs = []
        for i in range(numOfCodeWords):
            for j in range(i + 1, numOfCodeWords):
                pair_dist_exprs.append(dist_2d[word_idx[i], word_idx[j]])

        # Single minimum distance constraint (equivalent to all >= minDist)
        model += (cp.Minimum(pair_dist_exprs) >= minDist)

        def extractor():
            vals = word_idx.value().tolist()
            code = [list(all_words[v]) for v in vals]
            return {"code": code}

        return model, extractor

    # ---------- Large space: original character-by-character encoding ----------
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")
    model = cp.Model()

    # Convert dist_matrix to CPMpy array
    dist = cp.cpm_array(dist_matrix)

    # Build list of all pairwise distance sums
    pair_dist_exprs = []
    for row1, row2 in all_pairs(code):
        pair_sum = cp.sum([dist[row1[k], row2[k]] for k in range(codeWordLength)])
        pair_dist_exprs.append(pair_sum)

    # Single minimum distance constraint
    model += (cp.Minimum(pair_dist_exprs) >= minDist)

    # No symmetry breaking (consistent with baseline)

    def extractor():
        return {"code": code.value().tolist()}

    return model, extractor