import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Fixed-length error correction code model with:
    - Auxiliary distance variables for each pair and position.
    - Table constraints for the distance mapping (stronger propagation).
    - Cumulative sum variables with prefix lower bounds.
    - Lexicographic ordering symmetry breaking.

    Returns model and extractor.
    """
    nbCharacter = data["nbCharacter"]
    maxDist = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist = data["minDist"]
    dist_matrix = data["dist"]

    # Decision variables: codeword characters
    code = cp.intvar(0, nbCharacter - 1,
                     shape=(numOfCodeWords, codeWordLength),
                     name="code")

    # Auxiliary distance variables for unordered pairs (i < j) and positions
    dist_var = cp.intvar(0, maxDist,
                         shape=(numOfCodeWords, numOfCodeWords, codeWordLength),
                         name="dist_var")

    # Cumulative sum variables for each pair
    max_cum = codeWordLength * maxDist
    cumsum = cp.intvar(0, max_cum,
                       shape=(numOfCodeWords, numOfCodeWords, codeWordLength),
                       name="cumsum")

    model = cp.Model()

    # -----------------------------------------------------------------
    # 1. Channel: dist_var[i,j,k] == dist[code[i,k], code[j,k]]
    #    => encoded via a Table constraint for stronger propagation.
    #    Build the table of allowed (a, b, d) triples.
    # -----------------------------------------------------------------
    # Pre‑compute the allowed triples from the distance matrix
    allowed_tuples = []
    for a in range(nbCharacter):
        for b in range(nbCharacter):
            d = dist_matrix[a][b]
            allowed_tuples.append((a, b, d))

    # Apply Table constraint for each unordered pair (i < j) and position k
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            for k in range(codeWordLength):
                triple = [code[i, k], code[j, k], dist_var[i, j, k]]
                model += cp.Table(triple, allowed_tuples)

    # -----------------------------------------------------------------
    # 2. Cumulative sum chain and lower bounds (same as parent)
    # -----------------------------------------------------------------
    for i in range(numOfCodeWords):
        for j in range(i + 1, numOfCodeWords):
            # First position
            model += (cumsum[i, j, 0] == dist_var[i, j, 0])
            # Remaining positions
            for k in range(1, codeWordLength):
                model += (cumsum[i, j, k] == cumsum[i, j, k - 1] + dist_var[i, j, k])

            # Lower bounds on cumulative sum after each prefix
            for k in range(codeWordLength):
                remaining = (codeWordLength - k - 1) * maxDist
                needed = minDist - remaining
                if needed > 0:
                    model += (cumsum[i, j, k] >= needed)

            # Final total sum constraint (redundant but safe)
            model += (cumsum[i, j, codeWordLength - 1] >= minDist)

    # -----------------------------------------------------------------
    # 3. Symmetry breaking: lexicographic ordering of codewords
    # -----------------------------------------------------------------
    model += cp.LexChainLess(code)

    # Extractor returns the codeword matrix
    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor