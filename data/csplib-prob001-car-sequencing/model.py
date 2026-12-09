import cpmpy as cp

def build_model(data):
    """
    --- Problem description ---
    A number of cars are to be produced; they are not identical, because different
    options are available as variants on the basic model.
    The assembly line has different stations which install the various options
    (air-conditioning, sunroof, etc.).
    These stations have been designed to handle at most a certain percentage of
     the cars passing along the assembly line.
    Furthermore, the cars requiring a certain option must not be bunched together,
    otherwise the station will not be able to cope.
    Consequently, the cars must be arranged in a sequence so that the capacity of
    each station is never exceeded.
    For instance, if a particular station can only cope with at most half of the
    cars passing along the line, the sequence must be built so that at most 1 car
    in any 2 requires that option.

    --- JSON solution format ---
    key: "sequence"
    value: A list representing the sequence of car types in the assembly line; each car type is represented by a number starting from 0.
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "at_most": [int],        // List of maximum number of cars with each option in the corresponding slots
        "per_slots": [int],      // List of slot sizes for each option
        "demand": [int],         // List of demand for each car type
        "requires": [[0|1]]      // Matrix indicating which car type requires which option (1 if requires, 0 otherwise)
    }

    -----------------------------------------
    Builds the car sequencing model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
    """
    # 1. Unpack parameters
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]

    # 2. Derived parameters
    n_cars = sum(demand)
    n_options = len(at_most)
    n_types = len(demand)

    # Convert requires to a CPMpy array for easier indexing (numpy)
    requires_matrix = cp.cpm_array(requires)

    # 3. Decision Variables
    sequence = cp.intvar(0, n_types - 1, shape=n_cars, name="sequence")
    setup = cp.boolvar(shape=(n_cars, n_options), name="setup")

    # 4. Model Definition
    model = cp.Model()

    # Constraint: Demand satisfaction
    model += [cp.sum(sequence == t) == demand[t] for t in range(n_types)]

    # Constraint: Setup table consistency
    for s in range(n_cars):
        model += [setup[s, o] == requires_matrix[sequence[s], o] for o in range(n_options)]

    # Constraint: Capacity (at most X per Y slots)
    for o in range(n_options):
        for s in range(n_cars - per_slots[o] + 1):
            slot_range = range(s, s + per_slots[o])
            model += (cp.sum(setup[slot_range, o]) <= at_most[o])

    def extractor():
        return {"sequence": sequence.value().tolist()}

    return model, extractor
