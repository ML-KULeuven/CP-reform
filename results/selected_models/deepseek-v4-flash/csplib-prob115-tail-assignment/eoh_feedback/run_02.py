import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Builds the tail assignment model.
    Returns (model, extractor) where extractor returns the solution as JSON.
    """
    n_flights = data["n_flights"]
    n_planes = data["n_planes"]
    maint_freq = data["maint_freq"]
    network = data["network"]
    can_fly = data["can_fly"]
    carry_in = data["carry_in"]
    maint = data["maint"]

    N = n_flights + n_planes

    # Preprocessing
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # 1. Adjacency lists
    adj = {i: [] for i in range(N)}

    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight -> Depot (any flight can go to any plane's depot)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)

    # Depot -> Flight/Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p

        last_fl = carry_in_map[p + 1]                    # 1-based flight
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)            # empty route

    # 2. Variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    # Boolean edge variables: edge[u][i] is True iff successor[u] == adj[u][i]
    edge = {}
    for u in range(N):
        if adj[u]:
            edge[u] = [cp.boolvar(name=f"edge_{u}_{i}") for i in range(len(adj[u]))]

    model = cp.Model()

    # 3. Global circuit (ensures a single cycle covering all nodes)
    model += cp.Circuit(successor)

    # 4. Outgoing edge selection and successor definition
    for u in range(N):
        if not adj[u]:
            # No valid successor → unsat
            model += (successor[u] != successor[u])
            continue

        # Exactly one edge is chosen
        model += cp.sum(edge[u]) == 1

        # Restrict successor to the allowed set (helps propagation)
        model += cp.InDomain(successor[u], list(set(adj[u])))

        # Define successor, plane assignment and maintenance via ONE implication per edge
        for i, v in enumerate(adj[u]):
            # Plane assignment update
            if v >= n_flights:   # target is a depot
                plane_cond = (which_plane[v] == (which_plane[u] + 1) % n_planes)
            else:                # target is a flight
                plane_cond = (which_plane[v] == which_plane[u])

            # Maintenance counter update
            is_reset = (v >= n_flights or v in maint_set)
            if is_reset:
                maint_cond = (since_maint[v] == 0)
            else:
                maint_cond = (since_maint[v] == since_maint[u] + 1)

            # Single implication (combines successor equality, plane_cond, and maint_cond)
            model += edge[u][i].implies( (successor[u] == v) & plane_cond & maint_cond )

    # 5. Initial values for depots
    for p in range(n_planes):
        depot = n_flights + p
        model += (since_maint[depot] == 0)
        model += (which_plane[depot] == (p + 1) % n_planes)

    # 6. Can‑fly constraints (domain restriction on which_plane for flights)
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], list(set(flight_planes[f])))

    # Extractor
    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor