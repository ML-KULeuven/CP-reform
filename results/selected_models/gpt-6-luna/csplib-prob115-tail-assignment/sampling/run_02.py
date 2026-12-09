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

    # Construct the same permitted-successor sets as in the baseline.
    adjacency = [set() for _ in range(N)]

    for f1, f2 in network:
        adjacency[f1 - 1].add(f2 - 1)

    for f in range(n_flights):
        for p in range(n_planes):
            adjacency[f].add(n_flights + p)

    for p in range(n_planes):
        depot_node = n_flights + ((p - 1) % n_planes)
        last_flight = carry_in_map[p + 1]
        adjacency[depot_node].update(
            f2 - 1 for f1, f2 in network if f1 == last_flight
        )
        adjacency[depot_node].add(n_flights + p)

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()
    model += cp.Circuit(successor)

    # A Boolean variable for each permitted directed arc.
    arcs = {}
    outgoing = [[] for _ in range(N)]

    for u in range(N):
        for v in sorted(adjacency[u]):
            arc = cp.boolvar(name=f"arc_{u}_{v}")
            arcs[u, v] = arc
            outgoing[u].append((v, arc))

        if not outgoing[u]:
            model += (1 == 0)
            continue

        model += cp.sum([arc for _, arc in outgoing[u]]) == 1
        model += successor[u] == cp.sum(
            [v * arc for v, arc in outgoing[u]]
        )

    # Depot plane labels, using the same indexing convention as the baseline.
    for p in range(n_planes):
        model += which_plane[n_flights + p] == (p + 1) % n_planes

    # Flight eligibility: as in the baseline, flights with no listed
    # can_fly entries receive no additional restriction.
    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(flight_planes[f]))

    # Propagate plane and maintenance state along each selected arc.
    for (u, v), arc in arcs.items():
        is_depot_target = int(v >= n_flights)
        model += arc.implies(
            which_plane[v]
            == (which_plane[u] + is_depot_target) % n_planes
        )

        if v >= n_flights or v in maint_set:
            model += arc.implies(since_maint[v] == 0)
        else:
            model += arc.implies(since_maint[v] == since_maint[u] + 1)

    for p in range(n_planes):
        model += since_maint[n_flights + p] == 0

    def extractor():
        return {"successor": successor.value().tolist()}

    return model, extractor