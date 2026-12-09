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

    successors = [[] for _ in range(n_courses)]
    predecessors = [[] for _ in range(n_courses)]
    indegree = [0] * n_courses

    for c1, c2 in prerequisite:
        a, b = c1 - 1, c2 - 1
        successors[a].append(b)
        predecessors[b].append(a)
        indegree[b] += 1

    queue = [c for c in range(n_courses) if indegree[c] == 0]
    topo = []
    head = 0
    while head < len(queue):
        c = queue[head]
        head += 1
        topo.append(c)
        for nxt in successors[c]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)

    model = cp.Model()

    if len(topo) != n_courses:
        model += (0 < 0)
        curr = cp.intvar(0, max(0, n_periods - 1), shape=n_courses, name="curr")
    else:
        earliest = [0] * n_courses
        for c in topo:
            for nxt in successors[c]:
                earliest[nxt] = max(earliest[nxt], earliest[c] + 1)

        latest = [n_periods - 1] * n_courses
        for c in reversed(topo):
            for prev in predecessors[c]:
                latest[prev] = min(latest[prev], latest[c] - 1)

        if any(earliest[c] > latest[c] for c in range(n_courses)):
            model += (0 < 0)
            curr = cp.intvar(0, max(0, n_periods - 1), shape=n_courses, name="curr")
        else:
            curr = [
                cp.intvar(earliest[c], latest[c], name=f"curr_{c}")
                for c in range(n_courses)
            ]

            # Longest prerequisite-path distances for all reachable pairs.
            distance = [[-1] * n_courses for _ in range(n_courses)]
            for source in range(n_courses):
                distance[source][source] = 0
                for c in topo:
                    if distance[source][c] >= 0:
                        for nxt in successors[c]:
                            distance[source][nxt] = max(
                                distance[source][nxt],
                                distance[source][c] + 1,
                            )

            # Post only non-decomposable longest-path separations.
            for a in range(n_courses):
                for b in range(n_courses):
                    d_ab = distance[a][b]
                    if d_ab <= 0:
                        continue

                    decomposable = any(
                        k != a
                        and k != b
                        and distance[a][k] >= 0
                        and distance[k][b] >= 0
                        and distance[a][k] + distance[k][b] == d_ab
                        for k in range(n_courses)
                    )
                    if not decomposable:
                        model += (curr[b] >= curr[a] + d_ab)

    for p in range(n_periods):
        in_period = [curr[c] == p for c in range(n_courses)]
        period_courses = cp.sum(in_period)
        period_load = cp.sum(
            [course_load[c] * in_period[c] for c in range(n_courses)]
        )

        model += (period_courses >= courses_lb)
        model += (period_courses <= courses_ub)
        model += (period_load >= load_lb)
        model += (period_load <= load_ub)

    def extractor():
        return {"curr": [curr[c].value() for c in range(n_courses)]}

    return model, extractor