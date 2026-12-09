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

    F = n_flights
    N = n_flights + n_planes

    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Allowed successors
    adj = {i: set() for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)
    for f in range(F):
        for p in range(n_planes):
            adj[f].add(F + p)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = F + prev_p
        last_fl = carry_in_map[p + 1]
        for t in network:
            if t[0] == last_fl:
                adj[depot_node].add(t[1] - 1)
        adj[depot_node].add(F + p)

    is_reset = [1 if (i >= F or i in maint_set) else 0 for i in range(N)]

    model = cp.Model()

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, max(n_planes - 1, 0), shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model += cp.Circuit(successor)

    # One-hot arc encoding: X[(u,v)] true iff successor[u] == v
    X = {}
    for u in range(N):
        vs = sorted(adj[u])
        if not vs:
            model += (successor[u] != successor[u])
            continue
        for v in vs:
            X[(u, v)] = cp.boolvar(name=f"x_{u}_{v}")
        model += cp.sum([X[(u, v)] for v in vs]) == 1
        model += successor[u] == cp.sum([v * X[(u, v)] for v in vs])

    # Depot plane assignment
    for p in range(n_planes):
        model += (which_plane[F + p] == (p + 1) % n_planes)

    # Plane transitions and maintenance counters, reified per arc
    for (u, v), x in X.items():
        c = 1 if v >= F else 0
        if n_planes > 1:
            model += x.implies(which_plane[v] == (which_plane[u] + c) % n_planes)
        else:
            model += x.implies(which_plane[v] == 0)

        if is_reset[v]:
            model += x.implies(since_maint[v] == 0)
        else:
            model += x.implies(since_maint[v] == since_maint[u] + 1)

    # Can-fly restrictions
    flight_planes = {f: [] for f in range(F)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(F):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(set(flight_planes[f])))

    # Depots start with zero counter
    for p in range(n_planes):
        model += (since_maint[F + p] == 0)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor