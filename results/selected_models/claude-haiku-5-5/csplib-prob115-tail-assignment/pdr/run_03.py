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

    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    adj = {i: set() for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)
    for p in range(n_planes):
        depot_node = n_flights + (p - 1) % n_planes
        last_fl = carry_in_map[p + 1]
        for t in network:
            if t[0] == last_fl:
                adj[depot_node].add(t[1] - 1)
        adj[depot_node].add(n_flights + p)

    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)]

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=n_flights, name="since_maint")

    model = cp.Model()

    model += cp.Circuit(successor)
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])
        else:
            model += cp.Table([successor[u]], [[v] for v in sorted(adj[u])])

    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(flight_planes[f]))

    # Plane transitions: flight->flight keeps plane; depot-involving arcs use constant lookups.
    for u in range(N):
        for v in sorted(adj[u]):
            lit = (successor[u] == v)
            if v >= n_flights:
                tgt = (v - n_flights + 1) % n_planes
                if u >= n_flights:
                    src = (u - n_flights + 1) % n_planes
                    if (src + 1) % n_planes != tgt:
                        model += (successor[u] != v)
                else:
                    model += lit.implies(which_plane[u] == (tgt - 1) % n_planes)
            else:
                if u >= n_flights:
                    src = (u - n_flights + 1) % n_planes
                    model += lit.implies(which_plane[v] == src)
                else:
                    model += lit.implies(which_plane[v] == which_plane[u])

    for f in range(n_flights):
        if is_reset[f] == 1:
            model += (since_maint[f] == 0)
    for u in range(N):
        for v in sorted(adj[u]):
            if v < n_flights and is_reset[v] == 0:
                lit = (successor[u] == v)
                if u >= n_flights:
                    model += lit.implies(since_maint[v] == 1)
                else:
                    model += lit.implies(since_maint[v] == since_maint[u] + 1)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor