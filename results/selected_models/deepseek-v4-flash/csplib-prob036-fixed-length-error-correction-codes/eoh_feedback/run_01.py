import cpmpy as cp
import numpy as np
from cpmpy.expressions.utils import all_pairs

def build_model(data):
    """
    Builds the fixed-length error correction codes model using ternary
    Table constraints for each position and a redundant global aggregate
    for stronger propagation.
    """
    nbCharacter   = data["nbCharacter"]
    maxDist       = data["maxDist"]
    codeWordLength = data["codeWordLength"]
    numOfCodeWords = data["numOfCodeWords"]
    minDist       = data["minDist"]
    dist_matrix   = data["dist"]              # (nbCharacter x nbCharacter)

    # Decision variables: code[i][j] = character at position j of codeword i
    code = cp.intvar(0, nbCharacter - 1, shape=(numOfCodeWords, codeWordLength), name="code")

    model = cp.Model()

    # Precompute the full distance table: all triples (a, b, dist[a][b])
    distance_table = [[a, b, dist_matrix[a][b]] for a in range(nbCharacter)
                                                  for b in range(nbCharacter)]

    # Auxiliary distance variables for each unordered pair of codewords and each position
    # Domain: 0 .. maxDist
    pair_dist_vars = {}
    pair_list = list(all_pairs(range(numOfCodeWords)))
    for (i,j) in pair_list:
        for k in range(codeWordLength):
            d_var = cp.intvar(0, maxDist, name=f"d_{i}_{j}_{k}")
            pair_dist_vars[(i,j,k)] = d_var
            # Ternary table constraint: (code[i,k], code[j,k], d_var) must be in distance_table
            model += cp.Table([code[i,k], code[j,k], d_var], distance_table)

    # Enforce minimum distance per pair
    for (i,j) in pair_list:
        sum_dist = cp.sum([pair_dist_vars[(i,j,k)] for k in range(codeWordLength)])
        model += (sum_dist >= minDist)

    # Redundant global aggregate: total sum over all pairs and positions must be >= numPairs * minDist
    num_pairs = len(pair_list)
    model += (cp.sum([pair_dist_vars[(i,j,k)] for (i,j) in pair_list
                                               for k in range(codeWordLength)]) >= num_pairs * minDist)

    # Symmetry breaking: lexicographic order on consecutive codewords
    for i in range(numOfCodeWords - 1):
        model += cp.LexLess(code[i], code[i+1])

    def extractor():
        return {
            "code": code.value().tolist()
        }

    return model, extractor