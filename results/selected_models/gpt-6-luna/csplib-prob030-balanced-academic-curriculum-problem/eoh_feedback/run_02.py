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

    edges = [(c1 - 1, c2 - 1) for c1, c2 in prerequisite]

    successors = [[] for _ in range(n_courses)]
    indegree = [0] * n_courses
    for predecessor, successor in edges:
        successors[predecessor].append(successor)
        indegree[successor] += 1

    queue = [c for c in range(n_courses) if indegree[c] == 0]
    topo = []
    head = 0
    while head < len(queue):
        course = queue[head]
        head += 1
        topo.append(course)
        for successor in successors[course]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                queue.append(successor)

    # Use implied individual bounds only when they form valid domains.
    earliest = [0] * n_courses
    latest = [n_periods - 1] * n_courses
    if len(topo) == n_courses:
        for course in topo:
            for successor in successors[course]:
                earliest[successor] = max(
                    earliest[successor], earliest[course] + 1
                )

        for course in reversed(topo):
            for successor in successors[course]:
                latest[course] = min(latest[course], latest[successor] - 1)

        if any(earliest[c] > latest[c] for c in range(n_courses)):
            earliest = [0] * n_courses
            latest = [n_periods - 1] * n_courses

    curr = cp.cpm_array([
        cp.intvar(earliest[c], latest[c], name=f"curr_{c}")
        for c in range(n_courses)
    ])

    model = cp.Model()

    for predecessor, successor in edges:
        model += (curr[predecessor] < curr[successor])

    for period in range(n_periods):
        in_period = (curr == period)
        period_courses = cp.sum(in_period)
        period_load = cp.sum([
            in_period[course] * course_load[course]
            for course in range(n_courses)
        ])

        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

    def extractor():
        return {"curr": [curr[c].value() for c in range(n_courses)]}

    return model, extractor