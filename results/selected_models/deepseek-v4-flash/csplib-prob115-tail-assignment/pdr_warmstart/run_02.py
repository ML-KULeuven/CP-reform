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

    # Build initial adjacency (deduplicated)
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

    unique_adj = {u: list(set(adj[u])) for u in range(N)}

    # Precompute allowed planes per flight
    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    # Prune adjacency based on can‑fly compatibility
    curr_adj = {u: [] for u in range(N)}
    for u in range(N):
        if u < n_flights:  # flight
            allowed_u = flight_planes[u]
            for v in unique_adj[u]:
                if v < n_flights:
                    if allowed_u.intersection(flight_planes[v]):
                        curr_adj[u].append(v)
                else:
                    plane_of_depot = ((v - n_flights) + 1) % n_planes
                    if plane_of_depot in allowed_u:
                        curr_adj[u].append(v)
        else:  # depot
            plane_of_depot = ((u - n_flights) + 1) % n_planes
            for v in unique_adj[u]:
                if v < n_flights:
                    if plane_of_depot in flight_planes[v]:
                        curr_adj[u].append(v)
                else:
                    curr_adj[u].append(v)
    curr_adj = {u: list(set(lst)) for u, lst in curr_adj.items()}

    # Fixed state variables
    fixed_plane = {}
    fixed_since_maint = {}
    # Depots
    for p in range(n_planes):
        depot = n_flights + p
        fixed_plane[depot] = (p + 1) % n_planes
        fixed_since_maint[depot] = 0
    # Maintenance flights
    for f in maint_set:
        fixed_since_maint[f] = 0
    # Flights with single allowed plane
    for f in range(n_flights):
        if len(flight_planes[f]) == 1:
            fixed_plane[f] = next(iter(flight_planes[f]))

    # -----------------------------------------------------------------
    # Phase 1: Arc forcing (single outgoing/incoming, no state)
    # -----------------------------------------------------------------
    forced = {}
    # Single outgoing
    for u in range(N):
        if len(curr_adj[u]) == 1:
            forced[u] = curr_adj[u][0]
    # Single incoming (after forcing outgoing)
    indeg = {v: [] for v in range(N)}
    for u in range(N):
        if u in forced:
            continue
        for v in curr_adj[u]:
            indeg[v].append(u)
    for v in range(N):
        if len(indeg[v]) == 1 and indeg[v][0] not in forced:
            forced[indeg[v][0]] = v

    # -----------------------------------------------------------------
    # Phase 2: State propagation (one pass, no iterative loop)
    # -----------------------------------------------------------------
    # Propagate state along forced arcs
    for v in range(N):
        # Find u such that forced[u] == v
        pred_u = None
        for u, succ in forced.items():
            if succ == v:
                pred_u = u
                break
        if pred_u is not None and pred_u in fixed_plane and pred_u in fixed_since_maint:
            p_u = fixed_plane[pred_u]
            sm_u = fixed_since_maint[pred_u]
            if v >= n_flights:  # depot
                p_v = (p_u + 1) % n_planes
                sm_v = 0
            else:
                p_v = p_u
                sm_v = 0 if v in maint_set else sm_u + 1
            if v not in fixed_plane:
                fixed_plane[v] = p_v
            if v not in fixed_since_maint:
                fixed_since_maint[v] = sm_v

    # Prune adjacency using fixed planes of nodes
    for u in range(N):
        if u in forced:
            continue
        if u in fixed_plane:
            p = fixed_plane[u]
            new_list = []
            for v in curr_adj[u]:
                if v < n_flights:
                    if p in flight_planes[v]:
                        new_list.append(v)
                else:
                    if ((v - n_flights) + 1) % n_planes == p:
                        new_list.append(v)
            curr_adj[u] = new_list
    # Second round of outgoing forcing (only for nodes whose adjacency now is 1)
    for u in range(N):
        if u not in forced and len(curr_adj[u]) == 1:
            forced[u] = curr_adj[u][0]

    # Build final adjacency for non‑forced nodes
    final_adj = {}
    for u in range(N):
        if u in forced:
            continue
        final_adj[u] = curr_adj[u]

    # Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    pred = cp.intvar(0, N - 1, shape=N, name="pred")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # Core constraints
    model += cp.Circuit(successor)
    model += cp.Inverse(successor, pred)

    # Forced arcs
    for u, v in forced.items():
        model += (successor[u] == v)

    # Domain restrictions for non‑forced nodes
    for u in range(N):
        if u in forced:
            continue
        rem = final_adj[u]
        if not rem:
            model += (successor[u] != successor[u])
        else:
            model += cp.Table([successor[u]], [[v] for v in rem])

    # Fixed plane and since_maint
    for node, p in fixed_plane.items():
        model += (which_plane[node] == p)
    for node, sm in fixed_since_maint.items():
        model += (since_maint[node] == sm)

    # Can‑fly constraints for flights not yet fixed
    for f in range(n_flights):
        if f not in fixed_plane and flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in list(flight_planes[f])])

    # Transition constraints via pred
    for v in range(N):
        if v >= n_flights:  # depot
            model += (which_plane[v] == (which_plane[pred[v]] + 1) % n_planes)
        else:
            model += (which_plane[v] == which_plane[pred[v]])
            if v not in maint_set:
                model += (since_maint[v] == since_maint[pred[v]] + 1)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor