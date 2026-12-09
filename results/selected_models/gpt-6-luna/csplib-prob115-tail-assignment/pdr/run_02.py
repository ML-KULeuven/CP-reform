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

    eligible = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        eligible[f - 1].add(p - 1)

    # An empty eligibility list is unrestricted in the baseline.
    plane_domain = {
        f: eligible[f] if eligible[f] else set(range(n_planes))
        for f in range(n_flights)
    }

    adj = {u: set() for u in range(N)}

    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)

    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)

    for p in range(n_planes):
        depot = n_flights + ((p - 1) % n_planes)
        last_flight = carry_in_map[p + 1]
        for f1, f2 in network:
            if f1 == last_flight:
                adj[depot].add(f2 - 1)
        adj[depot].add(n_flights + p)

    def node_plane_domain(node):
        if node < n_flights:
            return plane_domain[node]
        return {(node - n_flights + 1) % n_planes}

    # Keep an arc only if some endpoint plane labels satisfy the baseline
    # transition: entering a depot advances the label by one; entering a
    # flight leaves it unchanged.
    filtered_adj = {u: set() for u in range(N)}
    for u in range(N):
        source_domain = node_plane_domain(u)
        for v in adj[u]:
            target_domain = node_plane_domain(v)
            increment = 1 if v >= n_flights else 0
            if any(
                q == (p + increment) % n_planes
                for p in source_domain
                for q in target_domain
            ):
                filtered_adj[u].add(v)

    reverse_adj = {v: set() for v in range(N)}
    for u in range(N):
        for v in filtered_adj[u]:
            reverse_adj[v].add(u)

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")

    flight_plane = cp.intvar(
        0, n_planes - 1, shape=n_flights, name="flight_plane"
    )
    node_plane = list(flight_plane) + [
        (p + 1) % n_planes for p in range(n_planes)
    ]

    reset = [u >= n_flights or u in maint_set for u in range(N)]
    counter_nodes = [u for u in range(n_flights) if not reset[u]]
    counter_index = {u: i for i, u in enumerate(counter_nodes)}
    counters = cp.intvar(
        0, maint_freq, shape=len(counter_nodes), name="since_maint"
    )

    def count_expr(node):
        if reset[node]:
            return 0
        return counters[counter_index[node]]

    node_counts = [count_expr(u) for u in range(N)]
    model = cp.Model()

    model += cp.Circuit(successor)
    model += cp.Inverse(successor, predecessor)

    for u in range(N):
        if filtered_adj[u]:
            model += cp.InDomain(successor[u], sorted(filtered_adj[u]))
        else:
            model += False

        if reverse_adj[u]:
            model += cp.InDomain(predecessor[u], sorted(reverse_adj[u]))
        else:
            model += False

    for f in range(n_flights):
        if eligible[f]:
            model += cp.InDomain(flight_plane[f], sorted(eligible[f]))

    for v in range(N):
        increment = 1 if v >= n_flights else 0
        model += node_plane[v] == (
            cp.Element(cp.cpm_array(node_plane), predecessor[v]) + increment
        ) % n_planes

        if v < n_flights and not reset[v]:
            model += counters[counter_index[v]] == (
                cp.Element(cp.cpm_array(node_counts), predecessor[v]) + 1
            )

    def extractor():
        return {"successor": successor.value().tolist()}

    return model, extractor