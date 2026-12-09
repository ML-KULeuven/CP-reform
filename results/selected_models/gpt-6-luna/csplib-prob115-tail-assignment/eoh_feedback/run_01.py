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

    # An empty eligibility set is unrestricted, as in the baseline.
    flight_planes = [set() for _ in range(n_flights)]
    for plane, flight in can_fly:
        flight_planes[flight - 1].add(plane - 1)

    adjacency = {u: set() for u in range(N)}

    for f1, f2 in network:
        adjacency[f1 - 1].add(f2 - 1)

    for f in range(n_flights):
        for p in range(n_planes):
            adjacency[f].add(n_flights + p)

    for p in range(n_planes):
        depot_node = n_flights + ((p - 1) % n_planes)
        last_flight = carry_in_map[p + 1]
        for f1, f2 in network:
            if f1 == last_flight:
                adjacency[depot_node].add(f2 - 1)
        adjacency[depot_node].add(n_flights + p)

    # Remove arcs incompatible with endpoint plane eligibility.
    for u in range(N):
        filtered = set()
        for v in adjacency[u]:
            if u < n_flights and v < n_flights:
                allowed_u = flight_planes[u]
                allowed_v = flight_planes[v]
                if allowed_u and allowed_v and allowed_u.isdisjoint(allowed_v):
                    continue
            elif u < n_flights and v >= n_flights:
                destination_plane = (v - n_flights + 1) % n_planes
                required_source_plane = (destination_plane - 1) % n_planes
                if (
                    flight_planes[u]
                    and required_source_plane not in flight_planes[u]
                ):
                    continue
            elif u >= n_flights and v < n_flights:
                source_plane = (u - n_flights + 1) % n_planes
                if (
                    flight_planes[v]
                    and source_plane not in flight_planes[v]
                ):
                    continue
            filtered.add(v)
        adjacency[u] = filtered

    successors = {u: sorted(adjacency[u]) for u in range(N)}
    arc = {
        (u, v): cp.boolvar(name=f"arc_{u}_{v}")
        for u in range(N)
        for v in successors[u]
    }
    incoming = {
        v: [(u, v) for u in range(N) if (u, v) in arc]
        for v in range(N)
    }

    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")
    rank = cp.intvar(0, N - 1, shape=N, name="rank")

    model = cp.Model()

    if N > 0:
        model += rank[0] == 0
    for u in range(1, N):
        model += rank[u] >= 1

    reset_nodes = set(range(n_flights, N)) | maint_set
    for v in reset_nodes:
        model += since_maint[v] == 0

    for u in range(N):
        model += cp.sum([arc[u, v] for v in successors[u]]) == 1
        model += cp.sum([arc[a] for a in incoming[u]]) == 1

        for v in successors[u]:
            selected = arc[u, v]

            # Strict rank increase rules out any disconnected subtour.
            if v != 0:
                model += selected.implies(rank[v] > rank[u])

            if v < n_flights:
                model += selected.implies(which_plane[v] == which_plane[u])
            else:
                destination_plane = (v - n_flights + 1) % n_planes
                required_source_plane = (destination_plane - 1) % n_planes
                model += selected.implies(which_plane[u] == required_source_plane)

            if v not in reset_nodes:
                model += selected.implies(
                    since_maint[v] == since_maint[u] + 1
                )

    for p in range(n_planes):
        model += which_plane[n_flights + p] == (p + 1) % n_planes

    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(flight_planes[f]))

    def extractor():
        successor = [None] * N
        for u in range(N):
            for v in successors[u]:
                if arc[u, v].value():
                    successor[u] = v
                    break
        return {"successor": successor}

    return model, extractor