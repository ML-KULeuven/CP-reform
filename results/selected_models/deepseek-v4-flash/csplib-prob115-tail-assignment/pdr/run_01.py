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

    # Fixed plane for each depot
    depot_plane = {n_flights + p: (p + 1) % n_planes for p in range(n_planes)}

    # Can‑fly mapping: flight → set of allowed planes
    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    # Build adjacency (prune all three edge types)
    adj = {i: [] for i in range(N)}

    # Flight → Flight (only if allowed plane sets intersect)
    for f1, f2 in network:
        u = f1 - 1
        v = f2 - 1
        if flight_planes[u] & flight_planes[v]:
            adj[u].append(v)

    # Flight → Depot (only depots reachable from allowed planes)
    for f in range(n_flights):
        for p in flight_planes[f]:
            depot = n_flights + ((p + 1) % n_planes)
            adj[f].append(depot)
        adj[f] = list(set(adj[f]))

    # Depot → Flight (only flights that depot’s plane can serve)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1] - 1  # 0‑based flight index
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl + 1]
        for v in valid_next:
            if p in flight_planes[v]:
                adj[depot_node].append(v)
        # Depot → next depot (always allowed)
        adj[depot_node].append(n_flights + p)

    # Decision variables – only for flights (0..n_flights-1)
    which_plane = cp.intvar(0, n_planes - 1, shape=n_flights, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=n_flights, name="since_maint")

    # Helper: plane/maintenance of any node (constant for depots)
    def plane_of(u):
        if u < n_flights:
            return which_plane[u]
        return depot_plane[u]

    def maint_of(u):
        if u < n_flights:
            return since_maint[u]
        return 0

    # Edge boolean variables
    x = {}
    for u in range(N):
        x[u] = [cp.boolvar(name=f"x_{u}_{v}") for v in adj[u]]

    model = cp.Model()

    # Exactly one outgoing edge per node (or impossible if no successors)
    succ_expr = []
    for u in range(N):
        if not adj[u]:
            model += (0 == 1)  # infeasible instance
            succ_expr.append(cp.intvar(0, N - 1))  # placeholder
        else:
            model += cp.sum(x[u]) == 1
            succ_expr.append(cp.sum([v * x[u][k] for k, v in enumerate(adj[u])]))

    # Hamiltonian circuit (using expressions directly)
    model += cp.Circuit(cp.cpm_array(succ_expr))

    # Can‑fly restrictions for flights
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    # Transition rules – two separate reified implications per edge (proven fastest)
    for u in range(N):
        if not adj[u]:
            continue
        for k, v in enumerate(adj[u]):
            e = x[u][k]

            # Plane condition
            if v >= n_flights:  # target is depot: plane rotates
                model += e.implies(plane_of(v) == (plane_of(u) + 1) % n_planes)
            else:  # target is flight: same plane
                model += e.implies(plane_of(v) == plane_of(u))

            # Maintenance condition
            if v >= n_flights or v in maint_set:  # reset
                model += e.implies(maint_of(v) == 0)
            else:  # normal flight: increment
                model += e.implies(maint_of(v) == maint_of(u) + 1)

    def extractor():
        succ_vals = [expr.value() for expr in succ_expr]
        return {
            "successor": succ_vals
        }

    return model, extractor