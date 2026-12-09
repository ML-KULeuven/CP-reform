import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Tail assignment model using edge indicator variables with one-way implication channel.
    Returns (model, extractor) where extractor outputs the successor list.
    """
    n_flights = data["n_flights"]
    n_planes = data["n_planes"]
    maint_freq = data["maint_freq"]
    network = data["network"]
    can_fly = data["can_fly"]
    carry_in = data["carry_in"]
    maint = data["maint"]

    N = n_flights + n_planes

    # Preprocess
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Adjacency: allowed successors for each node
    adj = {i: [] for i in range(N)}

    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight -> Depot (any depot)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)

    # Depot -> Flight / Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]   # 1‑based flight
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    # Static property arrays (used in implications)
    is_reset = [int(i >= n_flights or i in maint_set) for i in range(N)]
    is_depot = [int(i >= n_flights) for i in range(N)]

    # Allowed planes per flight (for can‑fly constraints)
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    # Decision variables
    succ = cp.intvar(0, N - 1, shape=N, name="succ")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # Restrict successor domain to allowed values (improves propagation)
    for u in range(N):
        if adj[u]:
            model += cp.InDomain(succ[u], set(adj[u]))
        else:
            # No outgoing edge: make model unsatisfiable
            model += (succ[u] != succ[u])

    # Edge indicator variables and one-way implication channel (no sum, no reification)
    edges = {}
    for u in range(N):
        if not adj[u]:
            continue
        e_list = []
        for v in adj[u]:
            e = cp.boolvar(name=f"e_{u}_{v}")
            edges[(u, v)] = e
            e_list.append(e)
            # If edge is taken, successor must be the target node
            model += e.implies(succ[u] == v)
        # Exactly one outgoing edge
        model += cp.sum(e_list) == 1

    # Circuit constraint (single cycle covering all nodes)
    model += cp.Circuit(succ)

    # Base plane assignment for depots
    for p in range(n_planes):
        model += which_plane[n_flights + p] == (p + 1) % n_planes

    # Plane rotation via edge implications (no Element)
    for (u, v), e in edges.items():
        d = is_depot[v]
        model += e.implies(which_plane[v] == (which_plane[u] + d) % n_planes)

    # Can‑fly constraints (use InDomain for clarity)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], flight_planes[f])

    # Base maintenance reset for depots
    for p in range(n_planes):
        model += since_maint[n_flights + p] == 0

    # Maintenance propagation via edge implications (no Element)
    for (u, v), e in edges.items():
        if is_reset[v]:
            model += e.implies(since_maint[v] == 0)
        else:
            model += e.implies(since_maint[v] == since_maint[u] + 1)

    def extractor():
        return {
            "successor": succ.value().tolist()
        }

    return model, extractor