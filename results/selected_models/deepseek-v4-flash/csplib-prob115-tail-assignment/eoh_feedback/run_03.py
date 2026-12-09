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

    -----------------------------------------
    Builds the tail assignment model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
    """
    n_flights = data["n_flights"]
    n_planes = data["n_planes"]
    maint_freq = data["maint_freq"]
    network = data["network"]
    can_fly = data["can_fly"]
    carry_in = data["carry_in"]
    maint = data["maint"]

    N = n_flights + n_planes

    # Preprocessing: carry_in map and maintenance set
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Build adjacency list: allowed successors for each node
    adj = {i: [] for i in range(N)}

    # Flight -> Flight (from network)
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
        last_fl = carry_in_map[p + 1]  # 1-based flight
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    # Precompute which nodes are "reset" (depots or maintenance flights)
    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)]

    # Allowed planes per flight (0‑based)
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    # ------------------------------------------------------------
    # Decision variables
    # ------------------------------------------------------------
    # Boolean edge variables: b[u][k] corresponds to adj[u][k]
    b = [None] * N
    for u in range(N):
        if adj[u]:
            b[u] = [cp.boolvar(name=f"b_{u}_{v}") for v in adj[u]]
        else:
            b[u] = []

    # Position variable for each node (0 = root depot), used for MTZ ordering
    position = cp.intvar(0, N - 1, shape=N, name="position")

    # Plane assignment and maintenance counter
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # ---------- Root depot (first depot) ----------
    root = n_flights   # depot 0
    model += (position[root] == 0)

    # ---------- Permutation constraints (exactly one outgoing / incoming) ----------
    # Outgoing: exactly one edge selected per node
    for u in range(N):
        if not adj[u]:
            model += (0 == 1)   # no outgoing edges → unsatisfiable
            continue
        model += cp.sum(b[u]) == 1

    # Incoming: for each node v, exactly one edge (u->v) selected
    incoming = {v: [] for v in range(N)}
    for u in range(N):
        for k, v in enumerate(adj[u]):
            incoming[v].append((u, k))
    for v in range(N):
        if not incoming[v]:
            model += (0 == 1)
            continue
        model += cp.sum(b[u][k] for (u, k) in incoming[v]) == 1

    # ---------- MTZ ordering constraints (inequality version) ----------
    for u in range(N):
        for k, v in enumerate(adj[u]):
            if v == root:
                # edge returning to root: predecessor must have position N-1
                model += b[u][k].implies(position[u] >= N - 1)
            else:
                # edge to non-root: position must increase by at least 1
                model += b[u][k].implies(position[v] >= position[u] + 1)

    # ---------- Plane assignment logic ----------
    # Fixed plane for depots
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # For each edge, enforce plane consistency
    for u in range(N):
        for v, bv in zip(adj[u], b[u]):
            if v >= n_flights:       # successor is a depot → plane changes
                model += bv.implies(which_plane[v] == (which_plane[u] + 1) % n_planes)
            else:                    # successor is a flight → plane stays same
                model += bv.implies(which_plane[v] == which_plane[u])

    # ---------- Can‑fly constraints ----------
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    # ---------- Maintenance logic ----------
    for u in range(N):
        for v, bv in zip(adj[u], b[u]):
            if is_reset[v]:
                model += bv.implies(since_maint[v] == 0)
            else:
                model += bv.implies(since_maint[v] == since_maint[u] + 1)

    # Depots start with zero flights since last maintenance
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    # ------------------------------------------------------------
    # Extractor: reconstruct successor from selected edges
    # ------------------------------------------------------------
    def extractor():
        succ_vals = []
        for u in range(N):
            if not adj[u]:
                succ_vals.append(-1)   # should never happen for a valid solution
            else:
                # find the unique edge with true Boolean
                found = False
                for v, bv in zip(adj[u], b[u]):
                    if bv.value():
                        succ_vals.append(v)
                        found = True
                        break
                if not found:
                    succ_vals.append(-1)
        return {"successor": succ_vals}

    return model, extractor