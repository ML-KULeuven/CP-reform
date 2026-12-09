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

    # Recreate the baseline's allowed arcs and reverse them.
    adj = {i: set() for i in range(N)}

    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)

    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)

    for p in range(n_planes):
        depot_node = n_flights + ((p - 1) % n_planes)
        last_fl = carry_in_map[p + 1]
        adj[depot_node].update(
            t[1] - 1 for t in network if t[0] == last_fl
        )
        adj[depot_node].add(n_flights + p)

    allowed_predecessors = {v: set() for v in range(N)}
    for u in range(N):
        for v in adj[u]:
            allowed_predecessors[v].add(u)

    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")
    flight_plane = cp.intvar(
        0, n_planes - 1, shape=n_flights, name="flight_plane"
    )
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    # Depot labels are fixed in the baseline, so represent them as constants
    # rather than decision variables.
    plane_values = list(flight_plane) + [
        (p + 1) % n_planes for p in range(n_planes)
    ]

    model = cp.Model()
    model += cp.Circuit(predecessor)

    for v in range(N):
        allowed = sorted(allowed_predecessors[v])
        if allowed:
            model += cp.InDomain(predecessor[v], allowed)
        else:
            model += predecessor[v] != predecessor[v]

    reset_nodes = set(maint_set)
    reset_nodes.update(range(n_flights, N))

    for p in range(n_planes):
        model += since_maint[n_flights + p] == 0

    for v in range(N):
        pred_plane = cp.Element(plane_values, predecessor[v])

        if v < n_flights:
            model += flight_plane[v] == pred_plane
        else:
            depot_plane = (v - n_flights + 1) % n_planes
            model += pred_plane == (depot_plane - 1) % n_planes

        if v in reset_nodes:
            model += since_maint[v] == 0
        else:
            pred_age = cp.Element(since_maint, predecessor[v])
            model += since_maint[v] == pred_age + 1

    # Preserve baseline semantics: only nonempty lists restrict eligibility.
    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(flight_plane[f], sorted(flight_planes[f]))

    def extractor():
        pred_values = predecessor.value().tolist()
        successor_values = [0] * N
        for v, u in enumerate(pred_values):
            successor_values[u] = v
        return {"successor": successor_values}

    return model, extractor