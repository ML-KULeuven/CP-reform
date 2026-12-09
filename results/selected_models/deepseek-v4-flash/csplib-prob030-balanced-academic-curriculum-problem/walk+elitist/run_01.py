import cpmpy as cp

def build_model(data):
    """
    Assign courses to periods respecting prerequisites, load bounds, and course count bounds.
    Uses per‑period reified sums and adds redundant total‑load and total‑count constraints.
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisites = data["prerequisite"]

    curr = cp.intvar(0, n_periods - 1, shape=n_courses, name="curr")
    model = cp.Model()

    # Period load and count variables
    period_load = cp.intvar(load_lb, load_ub, shape=n_periods, name="period_load")
    period_count = cp.intvar(courses_lb, courses_ub, shape=n_periods, name="period_count")

    for p in range(n_periods):
        in_period = (curr == p)
        # Link load and count to the reified sum
        model += (period_load[p] == cp.sum(in_period * course_load))
        model += (period_count[p] == cp.sum(in_period))

    # Redundant total constraints (strengthen propagation)
    total_load = sum(course_load)
    model += (cp.sum(period_load) == total_load)
    model += (cp.sum(period_count) == n_courses)

    # Prerequisite constraints
    for c1, c2 in prerequisites:
        model += (curr[c1 - 1] < curr[c2 - 1])

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor