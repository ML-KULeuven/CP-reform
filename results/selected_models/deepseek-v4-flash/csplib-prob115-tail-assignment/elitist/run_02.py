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

    # Preprocess
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Adjacency: allowed outgoing pairs
    adj = {i: [] for i in range(N)}
    # flight -> flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    # flight -> depot (any)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)
    # depot -> flight/depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        for f1, f2 in network:
            if f1 == last_fl:
                adj[depot_node].append(f2 - 1)
        adj[depot_node].append(n_flights + p)

    # Reverse adjacency (incoming edges)
    rev_adj = {v: [] for v in range(N)}
    for u in range(N):
        for v in adj[u]:
            rev_adj[v].append(u)

    # Boolean edge variables
    e = {}
    for u in range(N):
        for v in adj[u]:
            e[(u, v)] = cp.boolvar(name=f"e_{u}_{v}")

    # Position (ordering) variable for flights only – domain 0..n_flights-1
    pos = cp.intvar(0, n_flights - 1, shape=n_flights, name="pos")

    # Plane assignment (0..n_planes-1)
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")

    # Maintenance counter (0..maint_freq)
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # ---------- Exactly one outgoing per node ----------
    for u in range(N):
        model += cp.sum([e[(u, v)] for v in adj[u]]) == 1

    # ---------- Exactly one incoming per node ----------
    for v in range(N):
        model += cp.sum([e[(u, v)] for u in rev_adj[v]]) == 1

    # ---------- Acyclicity via strict inequality for flight-to-flight edges ----------
    for (u, v), ev in e.items():
        if u < n_flights and v < n_flights:  # both are flights
            model += ev.implies(pos[v] > pos[u])

    # ---------- Plane assignment propagation ----------
    # Base: depots
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    for (u, v), ev in e.items():
        if v >= n_flights:  # goes to depot → increment
            model += ev.implies(which_plane[v] == (which_plane[u] + 1) % n_planes)
        else:               # stays within flights → same plane
            model += ev.implies(which_plane[v] == which_plane[u])

    # ---------- Can‑fly constraints ----------
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            allowed = list(set(flight_planes[f]))
            model += cp.Table([which_plane[f]], [[p] for p in allowed])

    # ---------- Maintenance counter propagation ----------
    # Base: depots are reset
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    for (u, v), ev in e.items():
        if v >= n_flights or v in maint_set:
            model += ev.implies(since_maint[v] == 0)
        else:
            model += ev.implies(since_maint[v] == since_maint[u] + 1)

    # ---------- Extractor ----------
    def extractor():
        succ = [-1] * N
        for u in range(N):
            for v in adj[u]:
                if e[(u, v)].value():
                    succ[u] = v
                    break
        return {
            "successor": succ
        }

    return model, extractor