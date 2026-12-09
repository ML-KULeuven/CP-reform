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

    edges = [(c1 - 1, c2 - 1) for c1, c2 in prerequisite]
    max_p = n_periods - 1

    # Earliest feasible period via forward longest-path relaxation (bounded iterations)
    lo = [0] * n_courses
    for _ in range(n_courses):
        changed = False
        for a, b in edges:
            if lo[a] + 1 > lo[b]:
                lo[b] = min(lo[a] + 1, max_p + 1)
                changed = True
        if not changed:
            break

    # Latest feasible period via backward longest-path relaxation
    hi = [max_p] * n_courses
    for _ in range(n_courses):
        changed = False
        for a, b in edges:
            if hi[b] - 1 < hi[a]:
                hi[a] = max(hi[b] - 1, -1)
                changed = True
        if not changed:
            break

    # Build per-course domains, falling back to the full domain when the
    # computed interval is empty (the model is then infeasible via the
    # precedence constraints, which are kept below).
    doms = []
    for i in range(n_courses):
        l, h = lo[i], hi[i]
        if l < 0 or h > max_p or l > h:
            l, h = 0, max_p
        doms.append((l, h))

    curr = cp.cpm_array([cp.intvar(l, h, name=f"curr_{i}") for i, (l, h) in enumerate(doms)])

    model = cp.Model()

    # 1. Prerequisite constraints (unchanged semantics)
    for a, b in edges:
        model += (curr[a] < curr[b])

    # 2. Period constraints (unchanged semantics)
    for p in range(n_periods):
        in_period = (curr == p)
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [int(v) for v in curr.value().tolist()]}

    return model, extractor