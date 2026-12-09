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

    # ---------- 1. Build transitive closure with longest paths ----------
    # Adjacency (0‑based)
    forward = [[] for _ in range(n_courses)]
    for c1, c2 in prerequisite:
        forward[c1 - 1].append(c2 - 1)

    # Topological order (Kahn)
    indeg = [0] * n_courses
    for u in range(n_courses):
        for v in forward[u]:
            indeg[v] += 1
    order = []
    stack = [i for i in range(n_courses) if indeg[i] == 0]
    while stack:
        u = stack.pop()
        order.append(u)
        for v in forward[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)

    # longest_path[i][j] = maximum distance from i to j, 0 if unreachable
    longest = [[0] * n_courses for _ in range(n_courses)]
    for u in order:
        for v in forward[u]:
            longest[u][v] = max(longest[u][v], 1)
            # propagate to successors of v
            for w in range(n_courses):
                if longest[v][w] > 0:
                    longest[u][w] = max(longest[u][w], longest[u][v] + longest[v][w])

    # ---------- 2. Domain tightening using longest paths ----------
    earliest = [0] * n_courses
    latest = [n_periods - 1] * n_courses
    # forward pass: earliest[i] = max over predecessors p of (earliest[p] + longest[p][i])
    for i in range(n_courses):
        for p in range(n_courses):
            if longest[p][i] > 0:
                earliest[i] = max(earliest[i], earliest[p] + longest[p][i])
    # backward pass: latest[i] = min over successors s of (latest[s] - longest[i][s])
    for i in reversed(range(n_courses)):
        for s in range(n_courses):
            if longest[i][s] > 0:
                latest[i] = min(latest[i], latest[s] - longest[i][s])

    # ---------- 3. Variables with tightened domains ----------
    curr_vars = []
    for i in range(n_courses):
        lb = max(0, earliest[i])
        ub = min(n_periods - 1, latest[i])
        if lb > ub:  # safety fallback (should not happen for feasible instances)
            lb, ub = 0, n_periods - 1
        curr_vars.append(cp.intvar(lb, ub, name=f"curr_{i}"))
    curr = cp.cpm_array(curr_vars)

    # ---------- 4. Model ----------
    model = cp.Model()

    # Prerequisite constraints: original edges
    for c1, c2 in prerequisite:
        i1, i2 = c1 - 1, c2 - 1
        model += (curr[i1] < curr[i2])

    # Transitive precedence constraints with minimum lags
    for i in range(n_courses):
        for j in range(n_courses):
            d = longest[i][j]
            if d > 0:
                # curr[i] + d <= curr[j]
                model += (curr[i] + d <= curr[j])

    # Period load and count constraints (same as baseline)
    for p in range(n_periods):
        in_period = (curr == p)
        # load
        load_expr = cp.sum(in_period * course_load)
        model += (load_expr >= load_lb)
        model += (load_expr <= load_ub)
        # count
        count_expr = cp.sum(in_period)
        model += (count_expr >= courses_lb)
        model += (count_expr <= courses_ub)

    # ---------- 5. Extractor ----------
    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor