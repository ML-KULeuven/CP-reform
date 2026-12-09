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

    # Preprocess carry_in
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # ---------- Allowed planes per flight ----------
    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    # ---------- Build reduced adjacency ----------
    adj = [[] for _ in range(N)]

    # Flight -> Flight (only if a common plane exists)
    for f1, f2 in network:
        u, v = f1 - 1, f2 - 1
        if flight_planes[u] & flight_planes[v]:
            adj[u].append(v)

    # Flight -> Depot (only if depot's plane can fly this flight)
    for f in range(n_flights):
        for p in range(n_planes):
            if p in flight_planes[f]:
                adj[f].append(n_flights + p)

    # Depot -> Flight (only if depot's plane can fly this flight)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        for v in [t[1] - 1 for t in network if t[0] == last_fl]:
            if p in flight_planes[v]:
                adj[depot_node].append(v)
        # Next depot (always allowed)
        adj[depot_node].append(n_flights + p)

    # ---------- Build reverse adjacency ----------
    rev_adj = [[] for _ in range(N)]
    for u in range(N):
        for v in adj[u]:
            rev_adj[v].append(u)

    # ---------- Determine forced successors ----------
    forced_succ = [-1] * N
    # Unique outgoing
    for u in range(N):
        if len(adj[u]) == 1:
            forced_succ[u] = adj[u][0]
    # Unique incoming (only for nodes not already forced)
    for v in range(N):
        if len(rev_adj[v]) == 1:
            u = rev_adj[v][0]
            if forced_succ[u] == -1:
                forced_succ[u] = v

    # ---------- Decision variables ----------
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # ---------- Circuit and Inverse ----------
    model += cp.Circuit(successor)
    model += cp.Inverse(predecessor, successor)

    # ---------- Redundant AllDifferent (strengthens propagation) ----------
    model += cp.AllDifferent(successor)

    # ---------- Successor domain (InDomain on reduced adj) ----------
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])   # unsat
        else:
            model += cp.InDomain(successor[u], set(adj[u]))

    # ---------- Force successor for unique outgoing/incoming ----------
    for u in range(N):
        if forced_succ[u] != -1:
            model += (successor[u] == forced_succ[u])

    # ---------- Fixed depots ----------
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)
        model += (since_maint[n_flights + p] == 0)

    # ---------- Force flights with only one allowed plane ----------
    for f in range(n_flights):
        if len(flight_planes[f]) == 1:
            model += (which_plane[f] == next(iter(flight_planes[f])))

    # ---------- Can‑fly for flights with multiple planes ----------
    for f in range(n_flights):
        if len(flight_planes[f]) > 1:
            model += cp.InDomain(which_plane[f], flight_planes[f])

    # ---------- Plane and maintenance logic using predecessor ----------
    for v in range(N):
        u = predecessor[v]
        if v >= n_flights:
            # v is a depot -> plane increments from predecessor
            model += (which_plane[v] == (cp.Element(which_plane, u) + 1) % n_planes)
            model += (since_maint[v] == 0)
        else:
            # v is a flight -> same plane as predecessor
            model += (which_plane[v] == cp.Element(which_plane, u))
            if v in maint_set:
                model += (since_maint[v] == 0)
            else:
                model += (since_maint[v] == cp.Element(since_maint, u) + 1)

    # ---------- Extractor ----------
    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor