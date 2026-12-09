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

    # Preprocess data
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Build adjacency lists
    adj = {i: [] for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    # Precompute allowed planes per flight (can‑fly)
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    # Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # Circuit: each node has exactly one successor (permutation)
    model += cp.Circuit(successor)

    # Inverse channeling: successor and predecessor are mutual inverses
    model += cp.Inverse(successor, predecessor)

    # Valid successors (InDomain for the allowed set)
    for u in range(N):
        if adj[u]:
            model += cp.InDomain(successor[u], list(set(adj[u])))
        else:
            model += False

    # Fixed depot plane assignments (same as baseline)
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # Can‑fly constraints (InDomain)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], list(set(flight_planes[f])))

    # Predecessor‑based plane and maintenance constraints (one loop)
    for v in range(N):
        pred = predecessor[v]
        if v >= n_flights:              # v is a depot
            model += (which_plane[v] == (which_plane[pred] + 1) % n_planes)
            model += (since_maint[v] == 0)
        else:                           # v is a flight
            model += (which_plane[v] == which_plane[pred])
            if v in maint_set:
                model += (since_maint[v] == 0)
            else:
                model += (since_maint[v] == since_maint[pred] + 1)

    # Extra explicit depot constraints (redundant, but harmless, kept for clarity)
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor