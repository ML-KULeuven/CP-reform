import cpmpy as cp
import numpy as np
from collections import deque


def build_model(data):
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = np.array(data["course_load"], dtype=int)
    prerequisite = data["prerequisite"]     # list of (c1, c2) 1‑based

    # ---------- Prerequisite DAG analysis ----------
    # Build adjacency lists (0‑based)
    prereq_of = [[] for _ in range(n_courses)]   # prereq_of[c] = list of courses that must be before c
    succ_of = [[] for _ in range(n_courses)]      # succ_of[c] = list of courses that must be after c
    for c1, c2 in prerequisite:
        prereq_of[c2 - 1].append(c1 - 1)
        succ_of[c1 - 1].append(c2 - 1)

    # Topological order (Kahn's algorithm)
    indeg = [len(prereq_of[i]) for i in range(n_courses)]
    q = deque([i for i in range(n_courses) if indeg[i] == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in succ_of[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    # Earliest period = longest chain ending at course (including itself)
    earliest = [0] * n_courses
    for u in order:
        for v in prereq_of[u]:
            earliest[u] = max(earliest[u], earliest[v] + 1)
    # Latest period = n_periods - longest chain starting from course
    latest = [n_periods - 1] * n_courses
    for u in reversed(order):
        for v in succ_of[u]:
            latest[u] = min(latest[u], latest[v] - 1)

    # ---------- Decision variables ----------
    curr = cp.intvar(0, n_periods - 1, shape=n_courses, name="curr")
    model = cp.Model()

    # DAG-based domain reduction
    for c in range(n_courses):
        model += (curr[c] >= earliest[c])
        model += (curr[c] <= latest[c])

    # ---------- Upper bounds via Cumulative ----------
    # Course i uses resources from its start (period) with duration 1
    start = curr
    duration = cp.cpm_array([1] * n_courses)
    end = start + duration

    model += cp.Cumulative(start, duration, end, course_load, load_ub)
    model += cp.Cumulative(start, duration, end, [1] * n_courses, courses_ub)

    # ---------- Lower bounds via reified sums ----------
    total_load = int(np.sum(course_load))
    counts = cp.intvar(courses_lb, courses_ub, shape=n_periods, name="cnt")
    loads  = cp.intvar(load_lb, load_ub, shape=n_periods, name="ld")

    for p in range(n_periods):
        in_period = (curr == p)
        cnt_p = cp.sum(in_period)
        ld_p  = cp.sum(in_period * course_load)
        model += (counts[p] == cnt_p)
        model += (loads[p] == ld_p)
        model += (cnt_p >= courses_lb)
        model += (ld_p >= load_lb)
        # Upper bounds are already enforced by Cumulative; we keep them for safety
        model += (cnt_p <= courses_ub)
        model += (ld_p <= load_ub)

    # ---------- Redundant total and prefix sums ----------
    model += (cp.sum(counts) == n_courses)
    model += (cp.sum(loads) == total_load)

    for k in range(1, n_periods + 1):
        model += (cp.sum(counts[:k]) >= k * courses_lb)
        model += (cp.sum(counts[:k]) <= k * courses_ub)
        model += (cp.sum(loads[:k]) >= k * load_lb)
        model += (cp.sum(loads[:k]) <= k * load_ub)

    # ---------- Prerequisite inequalities (redundant, but kept for direct propagation) ----------
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor