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

    # ---------- Preprocessing: tighten variable domains ----------
    # Build adjacency for forward/backward propagation
    forward = [[] for _ in range(n_courses)]   # forward[pre] -> list of courses that depend on pre
    backward = [[] for _ in range(n_courses)]  # backward[course] -> list of its prerequisites
    for c1, c2 in prerequisite:
        forward[c1-1].append(c2-1)
        backward[c2-1].append(c1-1)

    # Earliest period for each course (forward propagation)
    earliest = [0] * n_courses
    changed = True
    while changed:
        changed = False
        for pre in range(n_courses):
            for course in forward[pre]:
                if earliest[course] < earliest[pre] + 1:
                    earliest[course] = earliest[pre] + 1
                    changed = True

    # Latest period for each course (backward propagation)
    latest = [n_periods - 1] * n_courses
    changed = True
    while changed:
        changed = False
        for course in range(n_courses):
            for pre in backward[course]:
                if latest[pre] > latest[course] - 1:
                    latest[pre] = latest[course] - 1
                    changed = True

    # Clamp to [0, n_periods-1] (already, but safe)
    earliest = [max(0, e) for e in earliest]
    latest = [min(n_periods - 1, l) for l in latest]

    # ---------- Decision variables with tightened domains ----------
    curr = [cp.intvar(earliest[i], latest[i]) for i in range(n_courses)]
    # wrap to allow vectorized operations
    curr = cp.cpm_array(curr)

    model = cp.Model()

    # ---------- Prerequisite constraints (same as baseline) ----------
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # ---------- Period constraints (same as baseline) ----------
    for p in range(n_periods):
        in_period = (curr == p)

        # Load per period
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        # Number of courses per period
        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [cur.value() for cur in curr]}

    return model, extractor