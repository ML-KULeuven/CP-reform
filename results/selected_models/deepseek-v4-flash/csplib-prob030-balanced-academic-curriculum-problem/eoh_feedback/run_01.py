import cpmpy as cp


def build_model(data):
    """
    Balanced academic curriculum model with Count for course counts.
    Removes domain-tightening preprocessing while keeping the global Count constraint.
    Semantically equivalent to the baseline.
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # Decision variables: period assigned to each course (0-indexed)
    curr = cp.intvar(0, n_periods - 1, shape=n_courses, name="curr")

    model = cp.Model()

    # 1. Prerequisite constraints
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # 2. Period constraints
    for p in range(n_periods):
        # Boolean indicator for courses in period p
        in_period = (curr == p)

        # Load constraints (weighted sum)
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        # Course count constraints – using global Count for stronger propagation
        period_courses = cp.Count(curr, p)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor