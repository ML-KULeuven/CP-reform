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

    adj = {i: set() for i in range(N)}

    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)

    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)

    for p in range(n_planes):
        depot = n_flights + ((p - 1) % n_planes)
        last_flight = carry_in_map[p + 1]
        for t1, t2 in network:
            if t1 == last_flight:
                adj[depot].add(t2 - 1)
        adj[depot].add(n_flights + p)

    incoming = {v: set() for v in range(N)}
    for u in range(N):
        for v in adj[u]:
            incoming[v].add(u)

    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    reset = [i >= n_flights or i in maint_set for i in range(N)]

    model = cp.Model()
    model += cp.Circuit(predecessor)

    for v in range(N):
        allowed_predecessors = sorted(incoming[v])
        if allowed_predecessors:
            model += cp.InDomain(predecessor[v], allowed_predecessors)
        else:
            model += predecessor[v] != predecessor[v]

    for p in range(n_planes):
        model += which_plane[n_flights + p] == (p + 1) % n_planes

    eligible = [set() for _ in range(n_flights)]
    for p, f in can_fly:
        eligible[f - 1].add(p - 1)

    for f in range(n_flights):
        if eligible[f]:
            model += cp.InDomain(which_plane[f], sorted(eligible[f]))

        model += which_plane[f] == cp.Element(
            which_plane, predecessor[f]
        )

    for p in range(n_planes):
        depot = n_flights + p
        model += cp.Element(
            which_plane, predecessor[depot]
        ) == p

    for v in range(N):
        if reset[v]:
            model += since_maint[v] == 0
        else:
            model += since_maint[v] == (
                cp.Element(since_maint, predecessor[v]) + 1
            )

    def extractor():
        pred_values = predecessor.value().tolist()
        successor_values = [0] * N
        for node, pred in enumerate(pred_values):
            successor_values[pred] = node
        return {"successor": successor_values}

    return model, extractor