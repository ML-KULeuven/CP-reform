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

    # adjacency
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

    # allowed plane sets per flight
    plane_allowed = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        plane_allowed[f - 1].append(p - 1)

    # node types: 0=normal, 1=maintenance, 2=depot
    node_type = np.zeros(N, dtype=int)
    for i in maint_set:
        node_type[i] = 1
    for i in range(n_flights, N):
        node_type[i] = 2

    # types present in adjacency per node (to skip unnecessary implications)
    type_sets = {}
    for u in range(N):
        types_present = set()
        for v in adj[u]:
            types_present.add(node_type[v])
        type_sets[u] = types_present

    # next_plane array: plane -> (plane+1)%n_planes
    next_plane = np.array([(p + 1) % n_planes for p in range(n_planes)], dtype=int)

    # Decision variables with tightened bounds
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    plane = cp.intvar(0, n_planes - 1, shape=N, name="plane")
    # since: per-node bounds
    since_lb = np.zeros(N, dtype=int)
    since_ub = np.full(N, maint_freq, dtype=int)
    for d in range(n_flights, N):          # depots: since = 0
        since_lb[d] = since_ub[d] = 0
    for f in range(n_flights):
        if f in maint_set:
            since_lb[f] = since_ub[f] = 0
        else:
            since_lb[f] = 1                # non-maint flights: since >= 1
    since = cp.intvar(0, maint_freq, shape=N, name="since")

    model = cp.Model()
    model += cp.Circuit(successor)

    # 1. Valid successor (Table)
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])  # impossible
        else:
            model += cp.Table([successor[u]], [[v] for v in set(adj[u])])

    # 2. Fix depot states (plane and since already forced by bounds, but explicit)
    for d in range(n_flights, N):
        model += (plane[d] == ((d - n_flights) + 1) % n_planes)
        model += (since[d] == 0)

    # 3. Fix maintenance flight since = 0 (already in bounds)
    for f in maint_set:
        model += (since[f] == 0)

    # 4. Flight plane domain restrictions
    for f in range(n_flights):
        if plane_allowed[f]:
            model += cp.InDomain(plane[f], plane_allowed[f])

    # 5. Transition constraints – three independent reified implications per node
    for u in range(N):
        pl_u = plane[u]
        sn_u = since[u]
        succ = successor[u]
        succ_type = cp.cpm_array(node_type)[succ]

        # Normal successors (type 0): same plane, since + 1
        if 0 in type_sets[u]:
            model += (succ_type == 0).implies(
                (plane[succ] == pl_u) & (sn_u < maint_freq) & (since[succ] == sn_u + 1)
            )

        # Maintenance successors (type 1): same plane, since = 0
        if 1 in type_sets[u]:
            model += (succ_type == 1).implies(
                (plane[succ] == pl_u) & (since[succ] == 0)
            )

        # Depot successors (type 2): next plane, since = 0
        if 2 in type_sets[u]:
            model += (succ_type == 2).implies(
                (plane[succ] == cp.Element(next_plane, pl_u)) & (since[succ] == 0)
            )

        # 6. (NEW) Redundant pruning: if since[u] == maint_freq, successor cannot be normal flight
        if 0 in type_sets[u]:
            model += (sn_u == maint_freq).implies(succ_type != 0)

    def extractor():
        return {"successor": successor.value().tolist()}

    return model, extractor