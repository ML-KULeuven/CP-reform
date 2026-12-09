import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Tail assignment: assign flights to aircraft tails subject to connectivity
    and maintenance constraints.
    """
    n_flights = data["n_flights"]
    n_planes = data["n_planes"]
    maint_freq = data["maint_freq"]
    network = data["network"]
    can_fly = data["can_fly"]
    carry_in = data["carry_in"]
    maint = data["maint"]

    N = n_flights + n_planes

    # Preprocess carry_in and maintenance set
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Build adjacency list
    adj = {i: [] for i in range(N)}

    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight -> Depot (any flight can go to any depot)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)

    # Depot -> Flight/Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]            # 1‑based flight number
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    # Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # Circuit constraint (single permutation covering all nodes)
    model += cp.Circuit(successor)

    # Valid successors (domain restriction via Table)
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])  # infeasible
        else:
            model += cp.Table([successor[u]], [[v] for v in set(adj[u])])

    # Fixed plane assignment for depot nodes
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # Per‑edge constraints for plane consistency and maintenance
    for u in range(N):
        for v in adj[u]:
            impl = (successor[u] == v)
            if v >= n_flights:  # v is a depot
                model += impl.implies(which_plane[v] == (which_plane[u] + 1) % n_planes)
                model += impl.implies(since_maint[v] == 0)
            else:               # v is a flight
                model += impl.implies(which_plane[v] == which_plane[u])
                if v in maint_set:
                    model += impl.implies(since_maint[v] == 0)
                else:
                    model += impl.implies(since_maint[v] == since_maint[u] + 1)

    # Explicit reset for depots (already implied, but safe)
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    # Explicit reset for maintenance flights (helps propagation)
    for f in maint_set:
        model += (since_maint[f] == 0)

    # Can‑fly constraints
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor