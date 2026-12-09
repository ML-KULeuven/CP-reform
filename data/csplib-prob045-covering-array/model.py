import cpmpy as cp
import itertools


def build_model(data):
    """
    --- Problem description ---
    Construct a covering array of strength t: for every subset of t rows, every
    combination of values appears in at least one column. A covering array number CAN(t,k,g) is the smallest b such that
    there exists a CA(t,k,g) of size b. Informally, any t distinct rows of the covering array must encode column-wise
    all numbers from 0 to g^(t−1) (repititions are allowed). An example of covering array CA(3,5,2) over the Boolean
    alphabet 0,1 is:

    0   0   0   0   0   1   1   1   1   1
    0   0   0   1   1   0   0   1   1   1
    0   0   1   0   1   0   1   0   1   1
    0   1   0   0   1   0   1   1   0   1
    0   1   1   1   0   1   0   0   0   1

    In this array, any t=3 rows encode all numbers from 0 (when the respective elements are 0,0,0) to 2^3−1=7 (when the
    elements are 1,1,1). E.g., the three top rows encode the following numbers (from left to right): 0,0,1,2,3,4,5,6,7,7;
    the three bottom rows encode numbers: 0,3,5,1,6,1,6,2,4,7.

    --- JSON solution format ---
    key: "matrix"
    value: A list of lists representing the covering array (0-based).
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "t": int,  # strength of the covering array
        "k": int,  # number of rows (factors)
        "g": int,  # number of values (levels) for each factor
        "b": int   # number of columns (tests)
    }

    -----------------------------------------
    Builds the covering array model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
    """
    t = data["t"]
    k = data["k"]
    g = data["g"]
    b = data["b"]

    # Decision Variables
    # matrix[r,c] = value in row r, column c
    matrix = cp.intvar(0, g - 1, shape=(k, b), name="matrix")

    model = cp.Model()

    row_combinations = list(itertools.combinations(range(k), t))
    value_tuples = list(itertools.product(range(g), repeat=t))

    for rows in row_combinations:
        for vals in value_tuples:
            # exists a column where all row-values match vals
            col_matches = []
            for c in range(b):
                # AND across the t row constraints, for this column c
                col_matches.append(cp.all([matrix[rows[i], c] == vals[i] for i in range(t)]))
            model += cp.any(col_matches)  # OR across columns
    
    def extractor():
        return {
            "matrix": matrix.value().tolist()
        }

    return model, extractor
