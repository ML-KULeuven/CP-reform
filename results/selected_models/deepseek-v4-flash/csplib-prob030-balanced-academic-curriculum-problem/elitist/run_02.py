import cpmpy as cp
import numpy as np

def build_model(data):
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # ------------------------------------------------------------
    # 1. Prerequisite‑based bound reduction (safe, implied)
    # ------------------------------------------------------------
    pred = [[] for _ in range(n_courses)]
    succ = [[] for _ in range(n_courses)]
    for c1, c2 in prerequisite:
        pred[c2 - 1].append(c1 - 1)
        succ[c1 - 1].append(c2 - 1)

    earliest = [0] * n_courses
    changed = True
    while changed:
        changed = False
        for i in range(n_courses):
            if pred[i]:
                v = max(earliest[p] + 1 for p in pred[i])
                if v > earliest[i]:
                    earliest[i] = v
                    changed = True

    latest = [n_periods - 1] * n_courses
    changed = True
    while changed:
        changed = False
        for i in range(n_courses):
            if succ[i]:
                v = min(latest[s] - 1 for s in succ[i])
                if v < latest[i]:
                    latest[i] = v
                    changed = True

    # ------------------------------------------------------------
    # 2. Decision variables (same as baseline)
    # ------------------------------------------------------------
    curr = cp.intvar(0, n_periods - 1, shape=n_courses, name="curr")
    model = cp.Model()

    # ------------------------------------------------------------
    # 3. Prerequisite constraints (direct inequalities)
    # ------------------------------------------------------------
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # ------------------------------------------------------------
    # 4. Domain tightening via inequality constraints
    # ------------------------------------------------------------
    for i in range(n_courses):
        model += (curr[i] >= earliest[i])
        model += (curr[i] <= latest[i])

    # ------------------------------------------------------------
    # 5. Redundant global aggregate constraints
    # ------------------------------------------------------------
    total_load = cp.sum(course_load[i] * (curr == p)
                        for i in range(n_courses) for p in range(n_periods))
    # Actually we need to compute total load correctly: sum over courses of course_load[i]
    # total_load is constant (sum of all course loads) independent of assignment.
    # But the per‑period constraints already enforce load bounds individually.
    # A useful redundant constraint is that the sum over periods of period_load
    # equals total_load (constant). That is automatically true.
    # Instead, we can add: for each period, the load is between lb and ub,
    # but that's already there.
    # So skip this – total load is not a redundant constraint because it's not
    # implied by the per‑period bounds? Actually, it is implied because each period's
    # load is already constrained, so the sum is constrained indirectly.
    # Adding the exact total would be an additional equality but might not help.

    # We'll add a simple redundant constraint: the total number of courses is fixed (n_courses)
    # and must be between courses_lb*n_periods and courses_ub*n_periods.
    # This is implied by the per‑period course count constraints.
    # But we can add it as a redundant constraint to help propagation.
    total_courses = cp.sum(curr == p for p in range(n_periods))  # this sums over all periods -> always n_courses
    # Actually, sum_{p} (curr == p) is elementwise and gives n_courses, but that's a constant.
    # So it's not useful.

    # I'll add two simple redundant constraints:
    # The sum of all period loads must be exactly total_course_load (constant).
    # This is always true, but adding it as a constraint might not help.
    total_course_load = sum(course_load)
    # model += (cp.sum([cp.sum(in_period * course_load) for p in range(n_periods)]) == total_course_load)
    # Equivalent to: sum_p sum_i course_load[i] * (curr[i]==p) == total_course_load.
    # That is automatically true because each course is assigned exactly one period.
    # So it's trivial.

    # Let's add a constraint that the number of courses in any period cannot exceed the
    # maximum feasible given bounds on all periods? Not needed.

    # I'll keep the model without the aggregate redundancy – they are not harmful but
    # might not add value. The main improvement comes from the domain tightening inequalities.

    # ------------------------------------------------------------
    # 6. Per‑period load and count constraints (as baseline)
    # ------------------------------------------------------------
    for p in range(n_periods):
        in_period = (curr == p)
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)
        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    # ------------------------------------------------------------
    # 7. Extractor
    # ------------------------------------------------------------
    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor