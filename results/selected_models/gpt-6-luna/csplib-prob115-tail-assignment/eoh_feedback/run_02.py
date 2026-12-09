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

    # Build the same adjacency relation as the baseline.
    adj = {u: set() for u in range(N)}

    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)

    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)

    for p in range(n_planes):
        depot_node = n_flights + (p - 1) % n_planes
        last_flight = carry_in_map[p + 1]

        for f1, f2 in network:
            if f1 == last_flight:
                adj[depot_node].add(f2 - 1)

        adj[depot_node].add(n_flights + p)

    # For a circuit with more than one node, self-arcs cannot be selected.
    # For a one-node circuit, retain the self-arc if the adjacency allows it.
    if N > 1:
        for u in range(N):
            adj[u].discard(u)

    edges = [(u, v) for u in range(N) for v in sorted(adj[u])]
    model = cp.Model()

    arc = {
        (u, v): cp.boolvar(name=f"arc_{u}_{v}")
        for u, v in edges
    }

    # Exactly one selected outgoing and incoming arc per node.
    for u in range(N):
        outgoing = [arc[u, v] for v in adj[u]]
        incoming = [arc[v, u] for v in range(N) if (v, u) in arc]

        if outgoing:
            model += cp.sum(outgoing) == 1
        else:
            model += (0 == 1)

        if incoming:
            model += cp.sum(incoming) == 1
        else:
            model += (0 == 1)

    # Strict rank increase on selected arcs, except arcs returning to node 0,
    # eliminates every subtour that does not contain node 0.
    rank = cp.intvar(0, N - 1, shape=N, name="rank")
    model += rank[0] == 0
    for v in range(1, N):
        model += rank[v] >= 1

    for u, v in edges:
        if v != 0:
            model += arc[u, v].implies(rank[v] > rank[u])

    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    for p in range(n_planes):
        depot = n_flights + p
        model += which_plane[depot] == (p + 1) % n_planes
        model += since_maint[depot] == 0

    # An empty eligibility list adds no restriction, matching the baseline.
    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(flight_planes[f]))

    # Propagate plane and maintenance state on selected arcs.
    for u, v in edges:
        selected = arc[u, v]
        next_plane = (
            which_plane[u] + (1 if v >= n_flights else 0)
        ) % n_planes
        model += selected.implies(which_plane[v] == next_plane)

        if v >= n_flights or v in maint_set:
            model += selected.implies(since_maint[v] == 0)
        else:
            model += selected.implies(
                since_maint[v] == since_maint[u] + 1
            )

    def extractor():
        successor = [None] * N
        for u, v in edges:
            if arc[u, v].value():
                successor[u] = v
        return {"successor": successor}

    return model, extractor