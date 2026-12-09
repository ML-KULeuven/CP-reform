import cpmpy as cp
import numpy as np


def build_model(data):
    """
    --- Problem description ---
    Assign flights to aircraft tails subject to connectivity and maintenance
    constraints. Each plane follows a feasible route through the flight network,
    maintenance is enforced at required points, and each flight is served by one plane.

    --- JSON solution format ---
    key: "successor"
    value: A list where successor[i] is the index of the next node in the route after node i (0-based index). Nodes 0..n_flights-1 represent flights, and nodes n_flights..n_flights+n_planes-1 represent depots. The route for each plane starts at its corresponding depot and follows the successor links until it returns to a depot.
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "n_flights": int,
        "n_planes": int,
        "maint_freq": int,
        "network": [[int,int]],
        "can_fly": [[int,int]],
        "carry_in": {str:int} or [int],
        "maint": [int]
    }
    """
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

    # 1. Build adjacency lists (valid successors for each node)
    adj = {i: [] for i in range(N)}
    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    # Flight -> Depot (any flight can end at any plane's end‑depot)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)
    # Depot -> Flight / Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1] - 1    # 0‑based flight index
        # Valid first flights for plane p (the flights that can follow the last flight of the previous plane)
        valid_next = [t[1] - 1 for t in network if t[0] - 1 == last_fl]
        adj[depot_node].extend(valid_next)
        # Self‑loop? No, the circuit requires a proper permutation; the next depot is a valid move
        adj[depot_node].append(n_flights + p)

    # 2. Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")          # the successor relation
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane") # plane assigned to each node
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")   # flights since last maintenance

    # Boolean indicators: b[u][i] is true iff successor[u] == adj[u][i]
    succ_options = [list(adj[u]) for u in range(N)]
    b = [None] * N
    for u in range(N):
        n_opts = len(succ_options[u])
        b[u] = cp.boolvar(shape=n_opts, name=f"b_{u}")

    model = cp.Model()

    # 3. Circuit constraint (ensures each node has exactly one predecessor)
    model += cp.Circuit(successor)

    # 4. Exactly one chosen successor per node, and link to successor variable
    for u in range(N):
        # exactly one indicator true
        model += cp.sum(b[u]) == 1
        # successor[u] equals the chosen value
        weighted = [v * b[u][i] for i, v in enumerate(succ_options[u])]
        model += successor[u] == cp.sum(weighted)

    # 5. Fixed plane assignment for depots
    for p in range(n_planes):
        model += which_plane[n_flights + p] == (p + 1) % n_planes

    # 6. Plane consistency: if u -> v, then plane(v) = plane(u) if v is a flight, else plane(u)+1 modulo n_planes
    for u in range(N):
        for i, v in enumerate(succ_options[u]):
            is_depot = v >= n_flights
            # expression for the target plane
            target_plane = (which_plane[u] + (1 if is_depot else 0)) % n_planes
            model += b[u][i].implies(which_plane[v] == target_plane)

    # 7. Can‑fly constraints (only certain planes may serve a flight)
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    # 8. Maintenance logic: maintenance resets at depots and maintenance flights
    # Reset nodes: depots and flights in maint_set
    reset_node = {v for v in range(N) if v >= n_flights or v in maint_set}
    for u in range(N):
        for i, v in enumerate(succ_options[u]):
            if v in reset_node:
                model += b[u][i].implies(since_maint[v] == 0)
            else:
                model += b[u][i].implies(since_maint[v] == since_maint[u] + 1)

    # 9. Initial condition: departs have since_maint = 0 (already enforced by the reset implications,
    #    but keep it explicit to avoid corner cases where a depot has no predecessor)
    for p in range(n_planes):
        model += since_maint[n_flights + p] == 0

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor