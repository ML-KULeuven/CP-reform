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

    # Plane restrictions per flight (empty set = unrestricted, as in baseline)
    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    def plane_ok(f, p):
        return (not flight_planes[f]) or (p in flight_planes[f])

    # Allowed arcs, pruned by plane feasibility
    adj = {i: set() for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)
    for f in range(n_flights):
        for p in range(n_planes):
            if plane_ok(f, p):
                adj[f].add(n_flights + p)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        for t in network:
            if t[0] == last_fl:
                adj[depot_node].add(t[1] - 1)
        adj[depot_node].add(n_flights + p)

    # Depot -> flight arcs force the flight's plane to (d+1) % P
    for d in range(n_planes):
        dn = n_flights + d
        new_plane = (d + 1) % n_planes
        adj[dn] = set(v for v in adj[dn]
                      if v >= n_flights or plane_ok(v, new_plane))

    succ_list = {u: sorted(adj[u]) for u in range(N)}
    pred_list = {v: [] for v in range(N)}
    for u in range(N):
        for v in succ_list[u]:
            pred_list[v].append(u)

    model = cp.Model()

    # Infeasible if some node has no outgoing arc (matches baseline)
    if any(len(succ_list[u]) == 0 for u in range(N)):
        z = cp.intvar(0, 0, name="infeas")
        model += (z == 1)

    # Boolean arc variables
    x = {}
    for u in range(N):
        for v in succ_list[u]:
            x[(u, v)] = cp.boolvar(name=f"x_{u}_{v}")

    # Degree constraints
    for u in range(N):
        if succ_list[u]:
            model += cp.sum([x[(u, v)] for v in succ_list[u]]) == 1
    for v in range(N):
        if pred_list[v]:
            model += cp.sum([x[(u, v)] for u in pred_list[v]]) == 1

    # Single tour via MTZ positions. The start depot has constant position 0;
    # every other node has position in 1..N-1 encoded directly in its domain.
    start = n_flights
    ord_list = []
    for v in range(N):
        if v == start:
            ord_list.append(0)
        else:
            ord_list.append(cp.intvar(1, N - 1, name=f"ord_{v}"))
    ordv = cp.cpm_array(ord_list)
    for (u, v), var in x.items():
        if v != start:
            model += var.implies(ordv[v] >= ordv[u] + 1)

    # Plane assignment
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(flight_planes[f]))

    for (u, v), var in x.items():
        if v >= n_flights:
            if u < n_flights:
                model += var.implies(which_plane[u] == (v - n_flights))
        else:
            if u < n_flights:
                model += var.implies(which_plane[v] == which_plane[u])
            else:
                model += var.implies(which_plane[v] == ((u - n_flights) + 1) % n_planes)

    # Maintenance counters
    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)]
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")
    for v in range(N):
        if is_reset[v]:
            model += (since_maint[v] == 0)
    for (u, v), var in x.items():
        if v < n_flights and not is_reset[v]:
            model += var.implies(since_maint[v] == since_maint[u] + 1)

    def extractor():
        successor = [0] * N
        for (u, v), var in x.items():
            if int(var.value()) == 1:
                successor[u] = int(v)
        return {
            "successor": successor
        }

    return model, extractor