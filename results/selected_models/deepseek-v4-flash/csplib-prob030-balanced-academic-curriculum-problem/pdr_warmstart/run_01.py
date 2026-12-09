import cpmpy as cp

def build_model(data):
    """
    Unpack data and build an efficient CPMpy model for the Balanced Academic Curriculum Problem.
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]          # list of ints
    prerequisite = data["prerequisite"]        # list of [int,int]

    # Convert to 0-based indices
    prereq = [(c1-1, c2-1) for c1, c2 in prerequisite]

    # ---- Prerequisite‑based domain tightening ----
    earliest = [0] * n_courses
    latest   = [n_periods - 1] * n_courses
    changed = True
    while changed:
        changed = False
        for c1, c2 in prereq:
            if earliest[c2] <= earliest[c1]:
                earliest[c2] = earliest[c1] + 1
                changed = True
            if latest[c1] >= latest[c2]:
                latest[c1] = latest[c2] - 1
                changed = True
    # Clamp bounds to the valid range
    earliest = [max(0, e) for e in earliest]
    latest   = [min(n_periods - 1, l) for l in latest]

    # ---- Decision variables with tightened domains ----
    curr = [cp.intvar(earliest[i], latest[i]) for i in range(n_courses)]

    model = cp.Model()

    # ---- Prerequisite constraints ----
    for c1, c2 in prereq:
        model += (curr[c1] < curr[c2])

    # ---- Per‑period load and cardinality constraints ----
    for p in range(n_periods):
        # Boolean indicators for this period
        in_period = [c == p for c in curr]

        # Sum of course loads in period p
        period_load = cp.sum([in_period[i] * course_load[i] for i in range(n_courses)])
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        # Number of courses assigned to period p
        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [c.value() for c in curr]}

    return model, extractor