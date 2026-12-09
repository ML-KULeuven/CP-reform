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

    # Build adjacency lists (pre‑compute allowed successors)
    adj = [[] for _ in range(N)]
    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    # Flight -> Depot (any flight can go to the end‑depot of any plane)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)
    # Depot -> Flight (first possible flight for that plane) and Depot -> next depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]      # 1‑based flight number
        # Valid next flights from this depot (must be first flight of plane p)
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        # Edge to the next depot (plane flies nothing)
        adj[depot_node].append(n_flights + p)

    # Boolean variables for each feasible edge
    b = [None] * N          # b[u] will be a list of BoolVar, one per v in adj[u]
    for u in range(N):
        b[u] = [cp.boolvar(name=f"b_{u}_{v}") for v in adj[u]]

    # Integer successor variable (kept for the Circuit constraint)
    successor = cp.intvar(0, N - 1, shape=N, name="successor")

    model = cp.Model()

    # Link Boolean indicators to successor variable
    for u in range(N):
        if not adj[u]:
            # No outgoing edge – problem is infeasible
            model += False
            continue
        # Exactly one outgoing edge chosen
        model += cp.sum(b[u]) == 1
        # successor[u] equals the chosen vertex
        model += successor[u] == cp.sum([v * b[u][idx] for idx, v in enumerate(adj[u])])

    # Circuit constraint (all nodes form cycles)
    model += cp.Circuit(successor)

    # Plane assignment variables
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    # Fix depots to their assigned plane numbers
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # Maintenance state variables
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")
    # Maintenance resets at depots and at flights that require maintenance
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])
    # Initialise depots (already covered by the loop below, but explicit)
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    # Plane and maintenance consistency along each chosen edge
    for u in range(N):
        for idx, v in enumerate(adj[u]):
            # Plane assignment
            delta = 1 if v >= n_flights else 0
            model += b[u][idx].implies(
                which_plane[v] == (which_plane[u] + delta) % n_planes
            )
            # Maintenance state
            if is_reset[v]:
                model += b[u][idx].implies(since_maint[v] == 0)
            else:
                model += b[u][idx].implies(since_maint[v] == since_maint[u] + 1)

    # Can‑fly constraints
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        allowed = flight_planes[f]
        if allowed:
            model += cp.Table([which_plane[f]], [[p] for p in allowed])

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor