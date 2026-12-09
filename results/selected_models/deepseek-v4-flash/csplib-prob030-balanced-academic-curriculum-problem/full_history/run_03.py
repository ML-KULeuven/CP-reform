import cpmpy as cp
import numpy as np
from collections import deque
import math

def build_model(data):
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # Build prerequisite DAG (0‑based)
    succ = [[] for _ in range(n_courses)]
    pred = [[] for _ in range(n_courses)]
    indeg = [0] * n_courses
    for c1, c2 in prerequisite:
        u, v = c1-1, c2-1
        succ[u].append(v)
        pred[v].append(u)
        indeg[v] += 1

    # Topological order (Kahn)
    topo = []
    q = deque([i for i in range(n_courses) if indeg[i] == 0])
    while q:
        u = q.popleft()
        topo.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    # Earliest possible period from prerequisites (depth)
    earliest = [0] * n_courses
    for u in topo:
        if pred[u]:
            earliest[u] = max(earliest[p] for p in pred[u]) + 1

    # Latest possible period from successors (reverse depth)
    latest = [n_periods - 1] * n_courses
    for v in reversed(topo):
        if succ[v]:
            latest[v] = min(latest[s] for s in succ[v]) - 1

    # Tighter bounds using capacity limits
    for i in range(n_courses):
        # From course count upper bound
        if pred[i]:
            earliest[i] = max(earliest[i], math.ceil(len(pred[i]) / courses_ub))
        if succ[i]:
            latest[i] = min(latest[i], n_periods - 1 - math.ceil(len(succ[i]) / courses_ub))

    # Clamp to valid range
    intervals = [(max(0, earliest[i]), min(n_periods-1, latest[i])) for i in range(n_courses)]

    # Decision variables with reduced domains
    curr = [cp.intvar(low, high, name=f"curr{i}") for i, (low, high) in enumerate(intervals)]

    model = cp.Model()

    # Prerequisite constraints (same as baseline)
    for c1, c2 in prerequisite:
        i1, i2 = c1-1, c2-1
        model += (curr[i1] < curr[i2])

    # Period constraints (reified sums, as baseline)
    for p in range(n_periods):
        eligible = [i for i in range(n_courses) if intervals[i][0] <= p <= intervals[i][1]]
        if not eligible:
            model += (0 >= courses_lb)
            model += (0 <= courses_ub)
            model += (0 >= load_lb)
            model += (0 <= load_ub)
        else:
            in_period = [curr[i] == p for i in eligible]
            # Course count
            cnt = cp.sum(in_period)
            model += (cnt >= courses_lb)
            model += (cnt <= courses_ub)
            # Load
            loads = [course_load[i] for i in eligible]
            period_load = cp.sum([in_period[j] * loads[j] for j in range(len(eligible))])
            model += (period_load >= load_lb)
            model += (period_load <= load_ub)

    # Redundant global sum constraints (strengthen propagation)
    model += (cp.sum(curr) >= cp.sum([intervals[i][0] for i in range(n_courses)]))
    model += (cp.sum(curr) <= cp.sum([intervals[i][1] for i in range(n_courses)]))

    def extractor():
        return {"curr": [c.value() for c in curr]}

    return model, extractor