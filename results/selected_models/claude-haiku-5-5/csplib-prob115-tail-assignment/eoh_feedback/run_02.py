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
    maint_set = set(int(f) - 1 for f in maint)

    # Candidate successors
    adj = {i: set() for i in range(N)}
    for f1, f2 in network:
        adj[int(f1) - 1].add(int(f2) - 1)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)
    for p in range(n_planes):
        depot_node = n_flights + (p - 1) % n_planes
        last_fl = carry_in_map[p + 1]
        for t in network:
            if int(t[0]) == last_fl:
                adj[depot_node].add(int(t[1]) - 1)
        adj[depot_node].add(n_flights + p)

    # Candidate predecessors
    radj = {v: set() for v in range(N)}
    for u in range(N):
        for v in adj[u]:
            radj[v].add(u)

    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[int(f) - 1].add(int(p) - 1)

    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(n_flights)]

    model = cp.Model()

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    pred = cp.intvar(0, N - 1, shape=N, name="pred")
    # Variables only for flights; depot values are constants inside the lookup arrays
    which_plane_f = cp.intvar(0, n_planes - 1, shape=n_flights, name="which_plane_f")
    since_maint_f = cp.intvar(0, maint_freq, shape=n_flights, name="since_maint_f")

    # Routing
    model += cp.Circuit(successor)
    model += cp.Inverse(successor, pred)

    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])
        else:
            model += cp.InDomain(successor[u], sorted(adj[u]))
        if not radj[u]:
            model += (pred[u] != pred[u])
        else:
            model += cp.InDomain(pred[u], sorted(radj[u]))

    # Lookup arrays: flight entries are variables, depot entries are constants
    WP = [which_plane_f[i] for i in range(n_flights)] + [(p + 1) % n_planes for p in range(n_planes)]
    SM = [since_maint_f[i] for i in range(n_flights)] + [0] * n_planes
    WP_arr = cp.cpm_array(WP)
    SM_arr = cp.cpm_array(SM)

    # Depots: predecessor must be on plane p
    for p in range(n_planes):
        v = n_flights + p
        model += (cp.Element(WP_arr, pred[v]) == p)

    # Flights
    for v in range(n_flights):
        model += (which_plane_f[v] == cp.Element(WP_arr, pred[v]))
        if is_reset[v]:
            model += (since_maint_f[v] == 0)
        else:
            model += cp.InDomain(since_maint_f[v], list(range(1, maint_freq + 1)))
            model += (since_maint_f[v] == cp.Element(SM_arr, pred[v]) + 1)

    # can_fly restrictions
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane_f[f], sorted(flight_planes[f]))

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor