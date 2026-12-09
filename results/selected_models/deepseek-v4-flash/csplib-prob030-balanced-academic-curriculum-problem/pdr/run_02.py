import cpmpy as cp


def build_model(data):
    """
    Builds the balanced academic curriculum model with tightened variable domains.
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # ---- compute feasible period bounds for each course ----
    earliest = [0] * n_courses
    latest = [n_periods - 1] * n_courses

    # forward propagation
    changed = True
    while changed:
        changed = False
        for c1, c2 in prerequisite:
            i1, i2 = c1 - 1, c2 - 1
            if earliest[i1] + 1 > earliest[i2]:
                earliest[i2] = earliest[i1] + 1
                changed = True
    # backward propagation
    changed = True
    while changed:
        changed = False
        for c1, c2 in prerequisite:
            i1, i2 = c1 - 1, c2 - 1
            if latest[i2] - 1 < latest[i1]:
                latest[i1] = latest[i2] - 1
                changed = True

    # ---- decision variables with tightened domains ----
    curr = [cp.intvar(earliest[i], latest[i]) for i in range(n_courses)]

    model = cp.Model()

    # 1. Prerequisite constraints (redundant but kept for clarity)
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # 2. Period constraints
    for p in range(n_periods):
        in_period = (cp.cpm_array(curr) == p)
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [c.value() for c in curr]}

    return model, extractor