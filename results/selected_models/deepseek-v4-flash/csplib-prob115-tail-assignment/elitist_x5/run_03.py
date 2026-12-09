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

    # Preprocessing
    carry_in_map = {int(k): int(v) for k, v in 
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Build adjacency (same as baseline)
    adj = {i: [] for i in range(N)}
    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    # Flight -> Depot
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)
    # Depot -> Flight/Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]  # 1‑based flight
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    # Decision variables
    # Boolean edge variables x[u][v] for each feasible edge
    x = {}
    for u in range(N):
        for v in set(adj[u]):                  # deduplicate
            x[(u, v)] = cp.boolvar(name=f"x_{u}_{v}")

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # Each node has exactly one outgoing edge
    for u in range(N):
        if adj[u]:
            model += (cp.sum([x[(u, v)] for v in set(adj[u])]) == 1)
        else:
            model += False   # unsatisfiable

    # Link successor to the chosen edge
    for u in range(N):
        if adj[u]:
            model += (successor[u] == cp.sum([v * x[(u, v)] for v in set(adj[u])]))

    # Circuit constraint (permutation)
    model += cp.Circuit(successor)

    # Plane‑assignment consistency (replaces Element(which_plane, succ))
    for u in range(N):
        if not adj[u]: continue
        for v in set(adj[u]):
            xuv = x[(u, v)]
            if v >= n_flights:
                model += xuv.implies(which_plane[v] == (which_plane[u] + 1) % n_planes)
            else:
                model += xuv.implies(which_plane[v] == which_plane[u])

    # Maintenance logic (replaces Element(since_maint, succ))
    for u in range(N):
        if not adj[u]: continue
        for v in set(adj[u]):
            xuv = x[(u, v)]
            if v >= n_flights or v in maint_set:
                model += xuv.implies(since_maint[v] == 0)
            else:
                model += xuv.implies(since_maint[v] == since_maint[u] + 1)

    # Depot plane assignment
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # Can‑fly constraints (same as baseline)
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    # Reset maintenance at depots (redundant but safe)
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor