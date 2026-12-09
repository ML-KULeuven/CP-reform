import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Tail assignment model.
    - Inverse(successor, predecessor) for bijection and channelling.
    - Flight‑ordering (strict inequality: order[succ] > order[i]).
    - Redundant bound: since_maint[i] <= order[i].
    - Explicit since_maint = 0 for all reset nodes (depots + maint flights).
    - Backward‑only maintenance propagation (forward omitted as redundant).
    - InDomain / equality for non‑singleton / forced domains.
    - Direct array indexing for element constraints.
    Semantics identical to the baseline.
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

    # Adjacency lists
    adj = {i: [] for i in range(N)}

    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight -> Depot (any flight can go to any plane's end-depot)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)

    # Depot -> Flight / Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]          # 1‑based flight
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    # Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")
    order = cp.intvar(0, n_flights - 1, shape=n_flights, name="order")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # ---- 1. Permutation (Inverse) + flight ordering ----
    model += cp.Inverse(successor, predecessor)
    for i in range(n_flights):
        succ = successor[i]
        model += (succ < n_flights).implies(order[succ] > order[i])

    # ---- 2. Redundant bound: since_maint cannot exceed position in plane ----
    for i in range(n_flights):
        model += (since_maint[i] <= order[i])

    # ---- 3. Valid successors – equality for singletons, InDomain otherwise ----
    for u in range(N):
        succ_set = set(adj[u])
        if not succ_set:
            model += (successor[u] != successor[u])   # fail
        elif len(succ_set) == 1:
            model += (successor[u] == next(iter(succ_set)))
        else:
            model += cp.InDomain(successor[u], succ_set)

    # ---- 4. Plane assignment logic ----
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    for u in range(N):
        succ = successor[u]
        is_depot = (succ >= n_flights)
        model += (which_plane[succ] == (which_plane[u] + is_depot) % n_planes)

    # ---- 5. Can‑fly constraints – equality for singletons, InDomain otherwise ----
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    for f in range(n_flights):
        plane_set = set(flight_planes[f])
        if not plane_set:
            model += (which_plane[f] != which_plane[f])   # fail
        elif len(plane_set) == 1:
            model += (which_plane[f] == next(iter(plane_set)))
        else:
            model += cp.InDomain(which_plane[f], plane_set)

    # ---- 6. Maintenance logic – explicit resets + backward propagation (no forward) ----
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    # Explicit zero for all reset nodes
    for i in range(N):
        if is_reset[i]:
            model += (since_maint[i] == 0)

    # Backward propagation: for every non‑reset node, since_maint[u] = since_maint[pred] + 1
    for u in range(N):
        if not is_reset[u]:
            pred = predecessor[u]
            model += (since_maint[u] == since_maint[pred] + 1)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor