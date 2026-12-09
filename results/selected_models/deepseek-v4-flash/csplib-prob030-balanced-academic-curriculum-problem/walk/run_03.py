import cpmpy as cp
import numpy as np
from collections import deque

def build_model(data):
    """
    Academic curriculum scheduling with tightened variable domains based on
    prerequisite graph preprocessing.
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # Build adjacency lists (0‑based indices)
    prereqs = [[] for _ in range(n_courses)]  # incoming edges
    succs   = [[] for _ in range(n_courses)]  # outgoing edges
    for c1, c2 in prerequisite:
        prereqs[c2-1].append(c1-1)   # c2 depends on c1
        succs[c1-1].append(c2-1)     # c1 precedes c2

    # Compute earliest possible period via forward topological order
    # (Kahn's algorithm on the prerequisite graph)
    in_degree = [len(prereqs[i]) for i in range(n_courses)]
    q = deque([i for i in range(n_courses) if in_degree[i] == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in succs[u]:
            in_degree[v] -= 1
            if in_degree[v] == 0:
                q.append(v)

    earliest = [0] * n_courses
    for u in order:
        for v in succs[u]:
            # strict inequality: curr[u] < curr[v]  => earliest[v] >= earliest[u] + 1
            earliest[v] = max(earliest[v], earliest[u] + 1)

    # Compute latest possible period via reverse topological order
    # (reverse of 'order')
    latest = [n_periods - 1] * n_courses
    for u in reversed(order):
        for v in succs[u]:
            # strict inequality: curr[u] < curr[v]  => latest[u] <= latest[v] - 1
            latest[u] = min(latest[u], latest[v] - 1)

    # Decision variables with reduced domains
    curr = [cp.intvar(earliest[c], latest[c]) for c in range(n_courses)]

    model = cp.Model()

    # Prerequisite constraints (still needed for propagation)
    for c1, c2 in prerequisite:
        model += (curr[c1-1] < curr[c2-1])

    # Load and course count per period
    for p in range(n_periods):
        in_period = [curr[c] == p for c in range(n_courses)]

        period_load = cp.sum([in_period[c] * course_load[c] for c in range(n_courses)])
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [c.value() for c in curr]}

    return model, extractor