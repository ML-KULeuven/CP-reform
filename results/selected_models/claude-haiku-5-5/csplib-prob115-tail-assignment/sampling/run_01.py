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

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # Boolean arc channels over the allowed pairs only
    arc = {}
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])
            continue
        targets = sorted(adj[u])
        for v in targets:
            arc[(u, v)] = cp.boolvar(name=f"arc_{u}_{v}")
        model += cp.sum([arc[(u, v)] for v in targets]) == 1
        model += successor[u] == cp.sum([v * arc[(u, v)] for v in targets])

    model += cp.Circuit(successor)

    # Depot plane assignment
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)
        model += (since_maint[n_flights + p] == 0)

    # Can-fly restrictions
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in sorted(set(flight_planes[f]))])

    # Plane transition and maintenance propagation, per allowed arc
    for (u, v), a in arc.items():
        if v >= n_flights:
            # Arc into a depot: plane advances by one, counter resets
            model += a.implies(which_plane[v] == (which_plane[u] + 1) % n_planes)
            model += a.implies(since_maint[v] == 0)
        else:
            # Arc to a flight: plane is unchanged
            model += a.implies(which_plane[v] == which_plane[u])
            if is_reset[v]:
                model += a.implies(since_maint[v] == 0)
            else:
                model += a.implies(since_maint[v] == since_maint[u] + 1)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor