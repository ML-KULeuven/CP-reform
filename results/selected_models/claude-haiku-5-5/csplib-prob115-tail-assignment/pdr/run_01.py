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

    adj_sets = {i: set() for i in range(N)}
    for f1, f2 in network:
        adj_sets[f1 - 1].add(f2 - 1)
    for f in range(n_flights):
        for p in range(n_planes):
            adj_sets[f].add(n_flights + p)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        for t in network:
            if t[0] == last_fl:
                adj_sets[depot_node].add(t[1] - 1)
        adj_sets[depot_node].add(n_flights + p)

    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)]

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    pred = cp.intvar(0, N - 1, shape=N, name="pred")
    which_plane = cp.intvar(0, P - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()
    model += cp.Circuit(successor)
    model += cp.Inverse(successor, pred)

    for u in range(N):
        if not adj_sets[u]:
            model += (successor[u] != successor[u])
        else:
            model += cp.InDomain(successor[u], sorted(adj_sets[u]))

    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % P)
        model += (since_maint[n_flights + p] == 0)

    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(flight_planes[f]))

    # Per-node plane and counter rules, read off the predecessor.
    for v in range(N):
        prev_plane = cp.Element(which_plane, pred[v])
        prev_sm = cp.Element(since_maint, pred[v])
        if v >= n_flights:
            model += (which_plane[v] == (prev_plane + 1) % P)
        else:
            model += (which_plane[v] == prev_plane)
        if is_reset[v]:
            model += (since_maint[v] == 0)
        else:
            model += (since_maint[v] == prev_sm + 1)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor