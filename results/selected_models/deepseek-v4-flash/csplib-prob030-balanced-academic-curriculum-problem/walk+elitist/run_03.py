import cpmpy as cp

def build_model(data):
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # Period assigned to each course (0‑based)
    curr = cp.intvar(0, n_periods - 1, shape=n_courses, name="curr")

    model = cp.Model()

    # 1. Prerequisite ordering
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # 2. Period constraints
    for p in range(n_periods):
        # Course count using dedicated global constraint
        period_courses = cp.Count(curr, p)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

        # Load bounds (reified equality is still needed)
        period_load = cp.sum(course_load * (curr == p))
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor