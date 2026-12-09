import cpmpy as cp


def build_model(data):
    """
    --- Problem description ---
    Assign each course to a period such that prerequisite constraints are respected
    and each period satisfies bounds on total load and number of courses.

    --- JSON solution format ---
    key: "curr"
    value: A list where curr[i] is the assigned period for course i (0-based index).
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "n_courses": int,
        "n_periods": int,
        "load_per_period_lb": int,
        "load_per_period_ub": int,
        "courses_per_period_lb": int,
        "courses_per_period_ub": int,
        "course_load": [int],
        "prerequisite": [[int,int]]
    }

    -----------------------------------------
    Builds the balanced academic curriculum model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # Decision Variables
    # curr[i] is the period assigned to course i
    # Using 0-based indexing for periods: 0 .. n_periods-1
    curr = cp.intvar(0, n_periods - 1, shape=n_courses, name="curr")

    model = cp.Model()

    # 1. Prerequisite constraints
    # c1 must be taken before c2 => curr[c1] < curr[c2]
    # Input course IDs are 1-based, so subtract 1 for array indexing
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # 2. Period constraints
    for p in range(n_periods):
        # Boolean indicator if course c is in period p
        in_period = (curr == p)

        # Load constraints
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        # Course count constraints
        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)
    
    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor
