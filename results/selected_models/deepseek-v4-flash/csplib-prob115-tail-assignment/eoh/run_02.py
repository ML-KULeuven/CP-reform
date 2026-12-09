import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Tail assignment with connectivity and maintenance constraints.
    Reformulation: replace weighted‑sum channeling with reified implications.
    """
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

    # is_reset[node] = 1 iff node is a depot or a maintenance flight
    is_reset = np.zeros(N, dtype=int)
    is_reset[n_flights:] = 1
    for f in maint_set:
        is_reset[f] = 1

    # Adjacency lists
    adj = {i: [] for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1] - 1  # 0‑based
        for (f1, f2) in network:
            if f1 - 1 == last_fl:
                adj[depot_node].append(f2 - 1)
        adj[depot_node].append(n_flights + p)

    # Allowed planes per flight
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    # Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    # Auxiliary Boolean variables for each feasible arc
    succ_is = []
    for u in range(N):
        succ_is.append([cp.boolvar(name=f"succ_{u}_{v}") for v in adj[u]])

    model = cp.Model()

    # Global circuit
    model += cp.Circuit(successor)

    # Domain restrictions (redundant, but cheap initial pruning)
    for u in range(N):
        model += cp.InDomain(successor[u], set(adj[u]))
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], set(flight_planes[f]))

    # Link auxiliary Booleans to successor variable (using reified implications)
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])  # unsatisfiable if no arcs
        else:
            model += cp.sum(succ_is[u]) == 1
            for idx, v in enumerate(adj[u]):
                model += succ_is[u][idx].implies(successor[u] == v)

    # Fixed plane assignment for depots
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # Explicit reset constraints (redundant but strengthens propagation)
    for node in range(N):
        if is_reset[node]:
            model += (since_maint[node] == 0)

    # Merged reified implication per arc: plane transition & maintenance update
    for u in range(N):
        for idx, v in enumerate(adj[u]):
            # Maintenance condition
            if is_reset[v]:
                maint_cond = (since_maint[v] == 0)
            else:
                maint_cond = (since_maint[v] == since_maint[u] + 1)

            # Plane condition
            if v >= n_flights:  # target is depot → plane increments
                plane_cond = (which_plane[v] == (which_plane[u] + 1) % n_planes)
            else:               # target is flight → plane stays same
                plane_cond = (which_plane[v] == which_plane[u])

            model += succ_is[u][idx].implies(maint_cond & plane_cond)

    # Extractor
    def extractor():
        return {"successor": successor.value().tolist()}

    return model, extractor