import cpmpy as cp

def build_model(data):
    """
    Balanced academic curriculum model with domain tightening.
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisites = data["prerequisite"]

    # Build adjacency lists for prerequisite graph
    # Courses are 0-indexed internally
    ingoing = [[] for _ in range(n_courses)]   # c2 -> list of c1 such that c1 < c2
    outgoing = [[] for _ in range(n_courses)]   # c1 -> list of c2 such that c1 < c2
    for c1, c2 in prerequisites:
        c1 -= 1   # 1-based to 0-based
        c2 -= 1
        ingoing[c2].append(c1)
        outgoing[c1].append(c2)

    # Compute earliest possible period for each course
    earliest = [0] * n_courses
    changed = True
    while changed:
        changed = False
        for c2 in range(n_courses):
            for c1 in ingoing[c2]:
                if earliest[c1] + 1 > earliest[c2]:
                    earliest[c2] = earliest[c1] + 1
                    changed = True

    # Compute latest possible period for each course
    latest = [n_periods - 1] * n_courses
    changed = True
    while changed:
        changed = False
        for c1 in range(n_courses):
            for c2 in outgoing[c1]:
                if latest[c2] - 1 < latest[c1]:
                    latest[c1] = latest[c2] - 1
                    changed = True

    # Decision variables with tightened domains
    # If tightening leads to empty domain, mark as unsatisfiable
    domain_ok = True
    curr = []
    for i in range(n_courses):
        lo = earliest[i]
        hi = latest[i]
        if lo > hi:
            domain_ok = False
            # still create a variable to avoid crash, but we'll add false later
            curr.append(cp.intvar(0, n_periods - 1))
        else:
            curr.append(cp.intvar(lo, hi, name=f"curr_{i}"))
    curr = cp.cpm_array(curr)

    model = cp.Model()

    # If domain is empty for any course, force unsat
    if not domain_ok:
        model += False      # unsatisfiable

    # Prerequisite constraints (already implied by domains, but keep for safety)
    for c1, c2 in prerequisites:
        c1 -= 1
        c2 -= 1
        model += (curr[c1] < curr[c2])

    # Period constraints (load and course count)
    for p in range(n_periods):
        in_period = (curr == p)
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    # Redundant total load constraint
    total_load = sum(course_load)
    model += (total_load >= load_lb * n_periods)
    model += (total_load <= load_ub * n_periods)

    # Redundant total courses constraint
    model += (n_courses >= courses_lb * n_periods)
    model += (n_courses <= courses_ub * n_periods)

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor