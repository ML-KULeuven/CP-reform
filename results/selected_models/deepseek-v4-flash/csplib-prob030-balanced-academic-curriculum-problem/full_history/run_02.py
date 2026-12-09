import cpmpy as cp
from collections import deque

def build_model(data):
    """
    --- Problem description ---
    Assign each course to a period such that prerequisite constraints are respected
    and each period satisfies bounds on total load and number of courses.

    --- JSON solution format ---
    key: "curr"
    value: A list where curr[i] is the assigned period for course i (0-based index).
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "n_courses": int,
        "n_periods": int,
        "load_per_period_lb": int,
        "load_per_period_ub": int,
        "courses_per_period_lb": int,
        "courses_per_period_ub": int,
        "course_load": [int],
        "prerequisite": [[int,int]]
    }

    -----------------------------------------
    Builds the balanced academic curriculum model.
    1. Unpacks the input data.
    2. Computes earliest and latest feasible period for each course from the prerequisite DAG.
    3. Defines decision variables (curr[i] ∈ [0, n_periods-1] but tightened).
    4. Adds prerequisite constraints (sparse) and per‑period load/count constraints.
    5. Returns the model and an extractor function.
    -----------------------------------------
    """
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # ------------------------------------------------------------------
    # 1. Build DAG and compute earliest/latest periods via BFS
    # ------------------------------------------------------------------
    # adjacency for successors and predecessors
    succ = [[] for _ in range(n_courses)]
    pred = [[] for _ in range(n_courses)]
    for c1, c2 in prerequisite:
        # convert 1‑based to 0‑based
        succ[c1 - 1].append(c2 - 1)
        pred[c2 - 1].append(c1 - 1)

    # earliest period: longest path from a source (no predecessors)
    earliest = [0] * n_courses
    # topological order (Kahn's algorithm)
    indeg = [len(pred[c]) for c in range(n_courses)]
    q = deque([c for c in range(n_courses) if indeg[c] == 0])
    topo = []
    while q:
        c = q.popleft()
        topo.append(c)
        for s in succ[c]:
            indeg[s] -= 1
            earliest[s] = max(earliest[s], earliest[c] + 1)
            if indeg[s] == 0:
                q.append(s)

    # latest period: longest path to a sink (no successors)
    latest = [n_periods - 1] * n_courses
    outdeg = [len(succ[c]) for c in range(n_courses)]
    q = deque([c for c in range(n_courses) if outdeg[c] == 0])
    # process in reverse topological order
    for c in reversed(topo):
        if outdeg[c] == 0:
            continue
        # latest[c] = min over successors of (latest[s] - 1)
        for s in succ[c]:
            latest[c] = min(latest[c], latest[s] - 1)

    # ------------------------------------------------------------------
    # 2. Decision variables with tightened domains
    # ------------------------------------------------------------------
    curr = []
    for c in range(n_courses):
        lb = max(0, earliest[c])
        ub = min(n_periods - 1, latest[c])
        curr.append(cp.intvar(lb, ub, name=f"curr_{c}"))
    curr = cp.cpm_array(curr)

    model = cp.Model()

    # ------------------------------------------------------------------
    # 3. Prerequisite constraints (as baseline)
    # ------------------------------------------------------------------
    for c1, c2 in prerequisite:
        model += (curr[c1 - 1] < curr[c2 - 1])

    # ------------------------------------------------------------------
    # 4. Period constraints (as baseline)
    # ------------------------------------------------------------------
    for p in range(n_periods):
        in_period = (curr == p)
        # Load bound
        period_load = cp.sum(in_period * course_load)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)
        # Course count bound
        period_courses = cp.sum(in_period)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    # ------------------------------------------------------------------
    # 5. Extractor
    # ------------------------------------------------------------------
    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor