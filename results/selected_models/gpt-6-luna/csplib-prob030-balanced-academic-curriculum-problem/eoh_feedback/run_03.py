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

    # Build the graph and its topological order for the existing domain bounds.
    successors = [[] for _ in range(n_courses)]
    indegree = [0] * n_courses
    edges = []
    for c1, c2 in prerequisite:
        u = c1 - 1
        v = c2 - 1
        edges.append((u, v))
        successors[u].append(v)
        indegree[v] += 1

    queue = [c for c in range(n_courses) if indegree[c] == 0]
    topo = []
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        topo.append(u)
        for v in successors[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)

    earliest = [0] * n_courses
    latest = [n_periods - 1] * n_courses

    if len(topo) == n_courses:
        for u in topo:
            for v in successors[u]:
                earliest[v] = max(earliest[v], earliest[u] + 1)

        for u in reversed(topo):
            for v in successors[u]:
                latest[u] = min(latest[u], latest[v] - 1)

        # Keep an edge only when it has no alternate path between its endpoints.
        # Duplicate edges are also safely removed.
        reduced_edges = []
        unique_edges = list(dict.fromkeys(edges))
        adjacency = [[] for _ in range(n_courses)]
        for u, v in unique_edges:
            adjacency[u].append(v)

        for edge in unique_edges:
            source, target = edge
            seen = {source}
            stack = [source]
            alternate_path_exists = False

            while stack and not alternate_path_exists:
                u = stack.pop()
                for v in adjacency[u]:
                    if (u, v) == edge:
                        continue
                    if v == target:
                        alternate_path_exists = True
                        break
                    if v not in seen:
                        seen.add(v)
                        stack.append(v)

            if not alternate_path_exists:
                reduced_edges.append(edge)
    else:
        # A cyclic graph is unsatisfiable under strict precedence; retain all
        # original constraints to preserve the baseline behavior.
        reduced_edges = edges

    curr = [
        cp.intvar(earliest[c], latest[c], name=f"curr_{c}")
        for c in range(n_courses)
    ]
    model = cp.Model()

    for u, v in reduced_edges:
        model += (curr[u] < curr[v])

    for p in range(n_periods):
        in_period = [curr[c] == p for c in range(n_courses)]
        period_load = cp.sum([
            in_period[c] * course_load[c]
            for c in range(n_courses)
        ])
        period_courses = cp.sum(in_period)

        model += (period_load >= load_lb)
        model += (period_load <= load_ub)
        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)

    def extractor():
        return {"curr": [var.value() for var in curr]}

    return model, extractor