import cpmpy as cp

def build_model(data):
    """
    --- Problem description ---
    Assign each course to a period such that prerequisite constraints are respected
    and each period satisfies bounds on total load and number of courses.

    --- JSON solution format ---
    key: "curr"
    value: A list where curr[i] is the assigned period for course i (0‑based index).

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
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # Decision variables: period assigned to each course (0‑based)
    curr = cp.intvar(0, n_periods - 1, shape=n_courses, name="curr")
    model = cp.Model()

    # 1. Prerequisite constraints
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # 2. Period constraints
    for p in range(n_periods):
        # Course count bounds using global Count constraint
        model += (cp.Count(curr, p) >= courses_lb)
        model += (cp.Count(curr, p) <= courses_ub)

        # Load bounds (reified sum, same as baseline)
        in_period = (curr == p)
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor