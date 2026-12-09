import cpmpy as cp
from collections import deque

def build_model(data):
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # Build adjacency lists (0‑based indices)
    prereq = [[] for _ in range(n_courses)]
    succ   = [[] for _ in range(n_courses)]
    indeg  = [0] * n_courses
    outdeg = [0] * n_courses
    for c1, c2 in prerequisite:
        c1 -= 1
        c2 -= 1
        prereq[c2].append(c1)
        succ[c1].append(c2)
        indeg[c2] += 1
        outdeg[c1] += 1

    # ---------- earliest feasible period ----------
    earliest = [0] * n_courses
    # Topological order (Kahn) gives a correct propagation order
    q = deque([i for i in range(n_courses) if indeg[i] == 0])
    while q:
        u = q.popleft()
        for v in succ[u]:
            if earliest[v] < earliest[u] + 1:
                earliest[v] = earliest[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    # Reset indeg for next pass
    for c1, c2 in prerequisite:
        indeg[c2-1] += 1

    # ---------- latest feasible period ----------
    latest = [n_periods - 1] * n_courses
    # Reverse topological order
    q = deque([i for i in range(n_courses) if outdeg[i] == 0])
    while q:
        u = q.popleft()
        for p in prereq[u]:
            if latest[p] > latest[u] - 1:
                latest[p] = latest[u] - 1
            outdeg[p] -= 1
            if outdeg[p] == 0:
                q.append(p)
    # Ensure latest >= earliest (necessary for feasibility)
    for i in range(n_courses):
        if latest[i] < earliest[i]:
            latest[i] = earliest[i]

    # ---------- decision variables with tightened domains ----------
    curr_vars = [cp.intvar(earliest[i], latest[i]) for i in range(n_courses)]
    curr = cp.cpm_array(curr_vars)  # enables broadcast operations

    model = cp.Model()

    # 1. Prerequisite constraints
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # 2. Period constraints
    for p in range(n_periods):
        in_period = (curr == p)

        # Load constraints
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        # Course count constraints
        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [v.value() for v in curr_vars]}

    return model, extractor