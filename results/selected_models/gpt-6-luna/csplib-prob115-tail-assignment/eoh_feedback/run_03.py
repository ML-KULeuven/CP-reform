import cpmpy as cp


def build_model(data):
    n_flights = data["n_flights"]
    n_planes = data["n_planes"]
    maint_freq = data["maint_freq"]
    network = data["network"]
    can_fly = data["can_fly"]
    carry_in = data["carry_in"]
    maint = data["maint"]

    N = n_flights + n_planes
    carry_in_map = {
        int(k): int(v)
        for k, v in (
            carry_in.items()
            if isinstance(carry_in, dict)
            else enumerate(carry_in, 1)
        )
    }
    maint_set = {f - 1 for f in maint}

    # The permitted successor graph matches the baseline adjacency rules.
    adjacency = [set() for _ in range(N)]
    for f1, f2 in network:
        adjacency[f1 - 1].add(f2 - 1)

    for f in range(n_flights):
        for p in range(n_planes):
            adjacency[f].add(n_flights + p)

    for p in range(n_planes):
        depot = n_flights + ((p - 1) % n_planes)
        last_flight = carry_in_map[p + 1]
        for source, target in network:
            if source == last_flight:
                adjacency[depot].add(target - 1)
        adjacency[depot].add(n_flights + p)

    def distances(graph, start):
        dist = [None] * N
        dist[start] = 0
        queue = [start]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in graph[u]:
                if dist[v] is None:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    reverse = [set() for _ in range(N)]
    for u in range(N):
        for v in adjacency[u]:
            reverse[v].add(u)

    dist_from_root = distances(adjacency, 0)
    dist_to_root = distances(reverse, 0)

    # Flight eligibility: an empty list is unrestricted, as in the baseline.
    eligible = [set() for _ in range(n_flights)]
    for plane, flight in can_fly:
        eligible[flight - 1].add(plane - 1)

    plane_domains = []
    for v in range(N):
        if v >= n_flights:
            plane_domains.append({(v - n_flights + 1) % n_planes})
        elif eligible[v]:
            plane_domains.append(set(eligible[v]))
        else:
            plane_domains.append(set(range(n_planes)))

    model = cp.Model()

    if any(dist_from_root[v] is None or dist_to_root[v] is None for v in range(N)):
        model += (0 == 1)
        rank_lb = [0] * N
        rank_ub = [N - 1] * N
    else:
        rank_lb = [dist_from_root[v] for v in range(N)]
        rank_ub = [N - dist_to_root[v] for v in range(N)]
        if any(rank_lb[v] > rank_ub[v] for v in range(N)):
            model += (0 == 1)

    # Prune arcs and plane values to a fixed point under necessary local
    # rank and plane-transition support conditions.
    possible = [set(succs) for succs in adjacency]
    changed = True
    while changed:
        changed = False

        for u in range(N):
            for v in list(possible[u]):
                rank_supported = (
                    v == 0
                    or rank_lb[u] + 1 <= rank_ub[v]
                )
                increment = 1 if v >= n_flights else 0
                plane_supported = any(
                    (p + increment) % n_planes in plane_domains[v]
                    for p in plane_domains[u]
                )
                if not rank_supported or not plane_supported:
                    possible[u].remove(v)
                    changed = True

        # Remove plane values with no support on any possible incident arc.
        for u in range(N):
            supported = set()
            for v in possible[u]:
                increment = 1 if v >= n_flights else 0
                supported.update(
                    p for p in plane_domains[u]
                    if (p + increment) % n_planes in plane_domains[v]
                )
            if supported and supported != plane_domains[u]:
                plane_domains[u] = supported
                changed = True

        for u in range(N):
            if not possible[u]:
                model += (0 == 1)

    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")
    rank = cp.intvar(0, N - 1, shape=N, name="rank")

    for v in range(N):
        if plane_domains[v]:
            model += cp.InDomain(which_plane[v], sorted(plane_domains[v]))
        else:
            model += (0 == 1)

    arcs = {}
    outgoing = [[] for _ in range(N)]
    incoming = [[] for _ in range(N)]

    for u in range(N):
        for v in sorted(possible[u]):
            arc = cp.boolvar(name=f"arc_{u}_{v}")
            arcs[u, v] = arc
            outgoing[u].append(arc)
            incoming[v].append(arc)

    for u in range(N):
        model += cp.sum(outgoing[u]) == 1
        model += cp.sum(incoming[u]) == 1

    model += rank[0] == 0
    for v in range(N):
        model += rank[v] >= rank_lb[v]
        model += rank[v] <= rank_ub[v]

    for (u, v), arc in arcs.items():
        # Strict rank progression prevents any disconnected selected cycle.
        if v != 0:
            model += arc.implies(rank[v] >= rank[u] + 1)

        if v >= n_flights:
            model += arc.implies(
                which_plane[v] == (which_plane[u] + 1) % n_planes
            )
        else:
            model += arc.implies(which_plane[v] == which_plane[u])

        if v >= n_flights or v in maint_set:
            model += arc.implies(since_maint[v] == 0)
        else:
            model += arc.implies(since_maint[v] == since_maint[u] + 1)

    for p in range(n_planes):
        depot = n_flights + p
        model += which_plane[depot] == (p + 1) % n_planes
        model += since_maint[depot] == 0

    def extractor():
        successor = [-1] * N
        for (u, v), arc in arcs.items():
            if arc.value():
                successor[u] = v
        return {"successor": successor}

    return model, extractor