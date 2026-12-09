import cpmpy as cp
from collections import deque

def build_model(data):
    """
    Enhanced model with global cumulative constraints for load and course count.
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # ---------- Build graph and compute earliest/latest bounds ----------
    adj = [[] for _ in range(n_courses)]
    radj = [[] for _ in range(n_courses)]
    indeg = [0] * n_courses
    for c1, c2 in prerequisite:
        u, v = c1 - 1, c2 - 1
        adj[u].append(v)
        radj[v].append(u)
        indeg[v] += 1

    q = deque([i for i in range(n_courses) if indeg[i] == 0])
    topo = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    earliest = [0] * n_courses
    for u in topo:
        for v in adj[u]:
            if earliest[v] < earliest[u] + 1:
                earliest[v] = earliest[u] + 1

    latest = [n_periods - 1] * n_courses
    for u in reversed(topo):
        for v in radj[u]:
            if latest[v] > latest[u] - 1:
                latest[v] = latest[u] - 1

    # ---------- Decision variables ----------
    curr = []
    for i in range(n_courses):
        lb = earliest[i]
        ub = latest[i]
        if lb > ub:
            lb, ub = 0, n_periods - 1   # fallback
        curr.append(cp.intvar(lb, ub, name=f"curr_{i}"))
    curr = cp.cpm_array(curr)

    # explicit period variables
    total_load = sum(course_load)
    period_load = [cp.intvar(load_lb, load_ub, name=f"load_{p}") for p in range(n_periods)]
    period_count = [cp.intvar(courses_lb, courses_ub, name=f"cnt_{p}") for p in range(n_periods)]

    model = cp.Model()

    # ---------- Link period variables ----------
    for p in range(n_periods):
        in_period = (curr == p)
        model += (period_load[p] == cp.sum(in_period * course_load))
        model += (period_count[p] == cp.sum(in_period))

    # ---------- Prerequisite constraints ----------
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # ---------- Total sum redundancies ----------
    model += (cp.sum(period_load) == total_load)
    model += (cp.sum(period_count) == n_courses)

    # ---------- Global cumulative constraints ----------
    # Load cumulative: each course occupies 1 time unit with demand = course_load
    start = curr
    duration = [1] * n_courses
    end = curr + 1
    demand_load = course_load
    model += cp.Cumulative(start, duration, end, demand_load, load_ub)

    # Count cumulative (demand = 1 per course)
    demand_count = [1] * n_courses
    model += cp.Cumulative(start, duration, end, demand_count, courses_ub)

    # ---------- Original cumulative prefix/suffix constraints ----------
    for p in range(n_periods):
        prefix_load_lb = sum(course_load[i] for i in range(n_courses) if latest[i] <= p)
        model += (cp.sum(period_load[:p+1]) >= prefix_load_lb)
        model += (cp.sum(period_load[:p+1]) <= (p+1) * load_ub)

        suffix_load_lb = sum(course_load[i] for i in range(n_courses) if earliest[i] >= p)
        model += (cp.sum(period_load[p:]) >= suffix_load_lb)
        model += (cp.sum(period_load[p:]) <= (n_periods - p) * load_ub)

        prefix_cnt_lb = sum(1 for i in range(n_courses) if latest[i] <= p)
        model += (cp.sum(period_count[:p+1]) >= prefix_cnt_lb)
        model += (cp.sum(period_count[:p+1]) <= (p+1) * courses_ub)

        suffix_cnt_lb = sum(1 for i in range(n_courses) if earliest[i] >= p)
        model += (cp.sum(period_count[p:]) >= suffix_cnt_lb)
        model += (cp.sum(period_count[p:]) <= (n_periods - p) * courses_ub)

    # ---------- Greedy lower bound (load) ----------
    greedy_load = [0] * n_periods
    order = sorted(range(n_courses), key=lambda i: (-latest[i], -course_load[i]))
    for i in order:
        lo = course_load[i]
        for p in range(latest[i], -1, -1):
            if greedy_load[p] + lo <= load_ub:
                greedy_load[p] += lo
                break
    prefix_greedy_lb = []
    acc = 0
    for p in range(n_periods):
        acc += greedy_load[p]
        prefix_greedy_lb.append(acc)
    for p in range(n_periods):
        model += (cp.sum(period_load[:p+1]) >= prefix_greedy_lb[p])

    # ---------- Extractor ----------
    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor