import cpmpy as cp


def build_model(data):
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = [int(w) for w in data["course_load"]]
    prerequisite = [(int(a) - 1, int(b) - 1) for a, b in data["prerequisite"]]

    P = n_periods
    n = n_courses

    # Implied period bounds from prerequisite chains (integer-only)
    lo = [0] * n
    for _ in range(n + 1):
        for c1, c2 in prerequisite:
            if lo[c1] + 1 > lo[c2]:
                lo[c2] = lo[c1] + 1
    hi = [P - 1] * n
    for _ in range(n + 1):
        for c1, c2 in prerequisite:
            if hi[c2] - 1 < hi[c1]:
                hi[c1] = hi[c2] - 1

    lo = [min(max(v, 0), P - 1) for v in lo]
    hi = [min(max(v, 0), P - 1) for v in hi]
    if any(lo[i] > hi[i] for i in range(n)):
        lo = [0] * n
        hi = [P - 1] * n

    curr = cp.cpm_array([cp.intvar(lo[i], hi[i], name=f"curr_{i}") for i in range(n)])

    model = cp.Model()

    # Prerequisites: c1 strictly before c2
    for c1, c2 in prerequisite:
        model += (curr[c1] < curr[c2])

    # Per-period load (weighted sum) and course count (Count expression)
    for p in range(P):
        in_period = (curr == p)
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)
        period_courses = cp.Count(curr, p)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [int(v) for v in curr.value().tolist()]}

    return model, extractor