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
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # ----- DAG and feasible period computation (longest path) -----
    pred = [[] for _ in range(n_courses)]  # prerequisite → course
    succ = [[] for _ in range(n_courses)]  # course → subsequent
    for c1, c2 in prerequisite:
        u = c1 - 1
        v = c2 - 1
        pred[v].append(u)
        succ[u].append(v)

    # Kahn's topological order
    indeg = [len(pred[i]) for i in range(n_courses)]
    q = deque()
    for i in range(n_courses):
        if indeg[i] == 0:
            q.append(i)
    topo = []
    while q:
        v = q.popleft()
        topo.append(v)
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)

    earliest = [0] * n_courses
    for v in topo:
        for u in pred[v]:
            if earliest[u] + 1 > earliest[v]:
                earliest[v] = earliest[u] + 1

    latest = [n_periods - 1] * n_courses
    for v in reversed(topo):
        for w in succ[v]:
            if latest[w] - 1 < latest[v]:
                latest[v] = latest[w] - 1

    # ----- Reduced Boolean variables per course -----
    b_vars = []          # list of cp bool arrays per course
    period_of = []       # for each course, list of actual period values for each boolean index
    for c in range(n_courses):
        lo = earliest[c]
        hi = latest[c]
        length = hi - lo + 1
        b_c = cp.boolvar(shape=length, name=f"b_{c}")
        b_vars.append(b_c)
        period_of.append(list(range(lo, hi+1)))

    model = cp.Model()

    # 1. Exactly one boolean per course
    for c in range(n_courses):
        model += (cp.sum(b_vars[c]) == 1)

    # 2. Prerequisite implications (logical, not arithmetic)
    for c1, c2 in prerequisite:
        u = c1 - 1
        v = c2 - 1
        lo_u, hi_u = earliest[u], latest[u]
        lo_v, hi_v = earliest[v], latest[v]
        # For each feasible period of u
        for offset_u, period_u in enumerate(period_of[u]):
            # Collect later indices of v (period > period_u)
            later_offsets = []
            for offset_v, period_v in enumerate(period_of[v]):
                if period_v > period_u:
                    later_offsets.append(offset_v)
            if len(later_offsets) > 0:
                later_any = cp.any(b_vars[v][later_offsets])
                model += (b_vars[u][offset_u]).implies(later_any)
            else:
                # u cannot be in this period because v cannot follow
                model += (b_vars[u][offset_u] == 0)

    # 3. Per‑period load and count variables
    load = [cp.intvar(load_lb, load_ub) for _ in range(n_periods)]
    count = [cp.intvar(courses_lb, courses_ub) for _ in range(n_periods)]

    for p in range(n_periods):
        load_expr = 0
        count_expr = 0
        for c in range(n_courses):
            lo, hi = earliest[c], latest[c]
            if lo <= p <= hi:
                idx = p - lo
                load_expr += course_load[c] * b_vars[c][idx]
                count_expr += b_vars[c][idx]
        model += (load[p] == load_expr)
        model += (count[p] == count_expr)

    # 4. Redundant total constraints (strengthen propagation)
    model += (cp.sum(load) == np.sum(course_load, dtype=int))
    model += (cp.sum(count) == n_courses)

    def extractor():
        curr = []
        for c in range(n_courses):
            vals = b_vars[c].value().tolist()
            for offset, v in enumerate(vals):
                if v:
                    curr.append(period_of[c][offset])
                    break
        return {"curr": curr}

    return model, extractor