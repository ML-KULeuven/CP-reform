import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Assign flights to aircraft tails subject to connectivity and maintenance
    constraints. Each plane follows a feasible route through the flight network,
    maintenance is enforced at required points, and each flight is served by one plane.

    JSON solution format:
        key: "successor"
        value: list where successor[i] is the index of the next node (0‑based).
               Nodes 0..n_flights‑1 are flights, nodes n_flights..n_flights+n_planes‑1
               are depots. The routes form a single cycle covering all nodes.
    """
    n_flights = data["n_flights"]
    n_planes = data["n_planes"]
    maint_freq = data["maint_freq"]
    network = data["network"]
    can_fly = data["can_fly"]
    carry_in = data["carry_in"]
    maint = data["maint"]

    N = n_flights + n_planes

    # Preprocess carry-in and maintenance sets
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Build adjacency list: valid successors for each node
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

    # Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    # Auxiliary rank variables for cycle decomposition (no AllDifferent)
    rank = cp.intvar(0, N - 1, shape=N, name="rank")

    model = cp.Model()

    # ---------- Cycle constraints ----------
    # 1) Permutation: each node has exactly one successor (and one predecessor)
    model += cp.AllDifferent(successor)

    # 2) Root node (first depot) gets rank 0
    root = n_flights
    model += (rank[root] == 0)

    # 3) For all nodes except root, if successor is not root, rank must increase
    #    (the case successor == root is allowed – it closes the cycle)
    for u in range(N):
        if u == root:
            continue
        model += (successor[u] != root).implies(rank[successor[u]] > rank[u])

    # ---------- Valid successor domains (Table constraints) ----------
    for u in range(N):
        if not adj[u]:
            # Contradiction if no legal successor – model unsatisfiable
            model += (successor[u] != successor[u])
        else:
            model += cp.Table([successor[u]], [[v] for v in set(adj[u])])

    # ---------- Plane assignment logic ----------
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    for u in range(N):
        succ = successor[u]
        is_depot = (succ >= n_flights)
        model += (cp.Element(which_plane, succ) == (which_plane[u] + is_depot) % n_planes)

    # ---------- Can‑fly constraints ----------
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    # ---------- Maintenance logic ----------
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    for u in range(N):
        succ = successor[u]
        succ_is_reset = cp.cpm_array(is_reset)[succ]
        succ_sm = cp.Element(since_maint, succ)

        model += (succ_is_reset == 1).implies(succ_sm == 0)
        model += (succ_is_reset == 0).implies(succ_sm == since_maint[u] + 1)

    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor