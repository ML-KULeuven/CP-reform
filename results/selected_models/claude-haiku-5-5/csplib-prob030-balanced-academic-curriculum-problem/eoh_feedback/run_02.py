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

    # Decision variables
    curr = cp.intvar(0, n_periods - 1, shape=n_courses, name="curr")

    model = cp.Model()

    # 1. Prerequisite constraints
    edges = [(c1 - 1, c2 - 1) for c1, c2 in prerequisite]
    for a, b in edges:
        model += (curr[a] < curr[b])

    # Longest prerequisite chain ending at i (lower bound on period)
    lo = [0] * n_courses
    for _ in range(n_courses):
        changed = False
        for a, b in edges:
            if lo[a] + 1 > lo[b]:
                lo[b] = lo[a] + 1
                changed = True
        if not changed:
            break

    # Longest dependant chain starting at i (upper bound on period)
    tail = [0] * n_courses
    for _ in range(n_courses):
        changed = False
        for a, b in edges:
            if tail[b] + 1 > tail[a]:
                tail[a] = tail[b] + 1
                changed = True
        if not changed:
            break
    hi = [(n_periods - 1) - tail[i] for i in range(n_courses)]

    # Redundant unary bounds implied by the precedence DAG
    for i in range(n_courses):
        if lo[i] > 0:
            model += (curr[i] >= lo[i])
        if hi[i] < n_periods - 1:
            model += (curr[i] <= hi[i])

    # 2. Period constraints: only courses whose window contains p can be in p
    for p in range(n_periods):
        cand = [i for i in range(n_courses) if lo[i] <= p <= hi[i]]
        if not cand:
            # No course can be in period p: loads and counts are 0
            model += (0 >= load_lb)
            model += (0 <= load_ub)
            model += (0 >= courses_lb)
            model += (0 <= courses_ub)
            continue

        in_period = [(curr[i] == p) for i in cand]
        loads = [course_load[i] for i in cand]

        period_load = cp.sum([in_period[k] * loads[k] for k in range(len(cand))])
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [int(v) for v in curr.value().tolist()]}

    return model, extractor