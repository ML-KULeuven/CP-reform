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

    # Build per-flight allowed planes list
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    # Build adjacency list, pruned by can_fly
    adj = {i: [] for i in range(N)}

    # Flight -> Flight (unchanged)
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight -> Depot (only depots of planes that can fly this flight)
    for f in range(n_flights):
        for p in flight_planes[f]:
            adj[f].append(n_flights + p)

    # Depot -> Flight / Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]

        # Flights reachable from the carry‑in flight that plane p can also serve
        for t in [t[1] - 1 for t in network if t[0] == last_fl]:
            if p in flight_planes[t]:
                adj[depot_node].append(t)

        # Depot -> next depot (always allowed)
        adj[depot_node].append(n_flights + p)

    # Precomputed flags
    is_depot = np.array([1 if i >= n_flights else 0 for i in range(N)])
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    # Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # Topological constraint (set of cycles covering all nodes)
    model += cp.Circuit(successor)
    # One‑to‑one correspondence between successor and predecessor
    model += cp.Inverse(successor, predecessor)

    # Valid successors (pruned adjacency)
    for u in range(N):
        succ_list = adj[u]
        if not succ_list:
            model += (successor[u] != successor[u])  # infeasible
        else:
            model += cp.Table([successor[u]], [[v] for v in set(succ_list)])

    # Depot initial conditions
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)
        model += (since_maint[n_flights + p] == 0)

    # Plane and maintenance propagation via predecessor
    for j in range(N):
        pred = predecessor[j]

        # Plane transition
        if is_depot[j]:
            model += (which_plane[j] == (which_plane[pred] + 1) % n_planes)
        else:
            model += (which_plane[j] == which_plane[pred])

        # Maintenance transition
        if is_reset[j]:
            model += (since_maint[j] == 0)
        else:
            model += (since_maint[j] == since_maint[pred] + 1)

    # Can‑fly constraints (still needed for flights reached from other flights)
    for f in range(n_flights):
        if flight_planes[f]:
            allowed = [[p] for p in flight_planes[f]]
            model += cp.Table([which_plane[f]], allowed)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor