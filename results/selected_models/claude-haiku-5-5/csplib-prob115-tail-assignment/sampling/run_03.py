import cpmpy as cp
import numpy as np


def build_model(data):
    n_flights = data["n_flights"]
    n_planes = data["n_planes"]
    maint_freq = data["maint_freq"]
    network = data["network"]
    can_fly = data["can_fly"]
    carry_in = data["carry_in"]
    maint = data["maint"]

    N = n_flights + n_planes
    P = n_planes

    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Adjacency (same as baseline)
    adj = {i: set() for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        for t in network:
            if t[0] == last_fl:
                adj[depot_node].add(t[1] - 1)
        adj[depot_node].add(n_flights + p)

    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)]

    # Variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, P - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # Structure
    model += cp.Circuit(successor)

    # Arc indicators and successor domains
    arcs = {}
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])
            continue
        vals = sorted(adj[u])
        model += cp.InDomain(successor[u], vals)
        for v in vals:
            b = cp.boolvar(name=f"b_{u}_{v}")
            model += ((successor[u] == v) == b)
            arcs[(u, v)] = b

    # Depot plane fixing
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % P)

    # Plane consistency per arc (no Element)
    for (u, v), b in arcs.items():
        if v >= n_flights:
            q = v - n_flights
            model += b.implies(which_plane[u] == q)
        else:
            model += b.implies(which_plane[u] == which_plane[v])

    # Can-fly restrictions
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(set(flight_planes[f])))

    # Maintenance per arc (no Element)
    for (u, v), b in arcs.items():
        if is_reset[v] == 1:
            model += b.implies(since_maint[v] == 0)
        else:
            model += b.implies(since_maint[v] == since_maint[u] + 1)

    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor