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

    # Build prerequisite graph (0‑based indices)
    pred = [[] for _ in range(n_courses)]
    succ = [[] for _ in range(n_courses)]
    for c1, c2 in prerequisite:
        c1 -= 1
        c2 -= 1
        pred[c2].append(c1)
        succ[c1].append(c2)

    # Topological sort (Kahn's algorithm)
    indeg = [len(p) for p in pred]
    queue = [i for i in range(n_courses) if indeg[i] == 0]
    topo = []
    while queue:
        u = queue.pop()
        topo.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    acyclic = (len(topo) == n_courses)
    if acyclic:
        # Earliest period (longest path from sources)
        earliest = [0] * n_courses
        for u in topo:
            for v in succ[u]:
                if earliest[u] + 1 > earliest[v]:
                    earliest[v] = earliest[u] + 1
        # Latest period (longest path to sinks, inverted)
        latest = [n_periods - 1] * n_courses
        for u in reversed(topo):
            for v in pred[u]:
                if latest[u] - 1 < latest[v]:
                    latest[v] = latest[u] - 1

        lb = [max(0, earliest[i]) for i in range(n_courses)]
        ub = [min(n_periods - 1, latest[i]) for i in range(n_courses)]
        # Fallback to full domain if bounds are inconsistent (cycle already excluded)
        for i in range(n_courses):
            if lb[i] > ub[i]:
                lb[i] = 0
                ub[i] = n_periods - 1
    else:
        # Cycle detected – keep full domain for all courses
        lb = [0] * n_courses
        ub = [n_periods - 1] * n_courses

    # Decision variables with tightened domains
    curr_list = [cp.intvar(lb[i], ub[i]) for i in range(n_courses)]
    curr = cp.cpm_array(curr_list)   # enable indexing by boolean expressions

    model = cp.Model()

    # Prerequisite constraints
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])   # (c1,c2) are 1‑based

    # Period constraints (load and course count)
    for p in range(n_periods):
        in_period = (curr == p)                     # boolean array per period

        # Total load in period p
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        # Number of courses in period p
        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor