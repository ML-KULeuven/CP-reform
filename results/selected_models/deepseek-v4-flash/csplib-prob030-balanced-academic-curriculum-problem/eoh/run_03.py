import cpmpy as cp
import numpy as np

def build_model(data):
    """
    Balanced academic curriculum model with:
    - Transitive closure of prerequisites as explicit constraints
    - Original direct prerequisite constraints (redundant, improve propagation)
    - Domain reduction via longest‑path bounds encoded in variable domains
    - Period‑wise load and course count constraints
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # ---------- adjacency matrix (direct prerequisites) ----------
    adj = np.zeros((n_courses, n_courses), dtype=bool)
    for c1, c2 in prerequisite:
        adj[c1 - 1, c2 - 1] = True

    # ---------- transitive closure (Floyd‑Warshall) ----------
    closure = adj.copy()
    for k in range(n_courses):
        row_k = closure[k, :]
        for i in range(n_courses):
            if closure[i, k]:
                closure[i, :] = np.logical_or(closure[i, :], row_k)

    # ---------- longest path from a source (min_period) ----------
    indeg = np.sum(adj, axis=0)
    topo = []
    stack = [i for i in range(n_courses) if indeg[i] == 0]
    while stack:
        u = stack.pop()
        topo.append(u)
        for v in np.where(adj[u, :])[0]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)

    min_period = np.zeros(n_courses, dtype=int)
    for u in topo:
        for v in np.where(adj[u, :])[0]:
            min_period[v] = max(min_period[v], min_period[u] + 1)

    # ---------- longest path to a sink (max_period) ----------
    rev_adj = adj.T
    max_period = np.full(n_courses, n_periods - 1, dtype=int)
    for u in reversed(topo):
        for pre in np.where(rev_adj[u, :])[0]:
            max_period[pre] = min(max_period[pre], max_period[u] - 1)

    # ---------- decision variables with tightened domains ----------
    curr = cp.cpm_array([
        cp.intvar(min_period[i], max_period[i], name=f"curr_{i}")
        for i in range(n_courses)
    ])

    model = cp.Model()

    # ---------- transitive closure constraints ----------
    for i in range(n_courses):
        for j in range(n_courses):
            if closure[i, j]:
                model += (curr[i] < curr[j])

    # ---------- direct prerequisite constraints (redundant, improve propagation) ----------
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # ---------- period load and course count constraints ----------
    course_load_arr = np.array(course_load, dtype=int)
    for p in range(n_periods):
        in_period = (curr == p)

        # total load in period p
        load = cp.sum(in_period * course_load_arr)
        model += (load >= load_lb)
        model += (load <= load_ub)

        # number of courses in period p
        count = cp.sum(in_period)
        model += (count >= courses_lb)
        model += (count <= courses_ub)

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor