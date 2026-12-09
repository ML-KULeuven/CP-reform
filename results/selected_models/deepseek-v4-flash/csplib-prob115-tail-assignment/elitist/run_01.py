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

    # --- preprocessing ---
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # allowed arcs (as list of (u,v) pairs)
    arcs = []
    for u in range(N):
        if u < n_flights:
            # flight -> flight
            for f1, f2 in network:
                if f1 - 1 == u:
                    arcs.append((u, f2 - 1))
            # flight -> any depot
            for p in range(n_planes):
                arcs.append((u, n_flights + p))
        else:
            # depot -> flight or depot
            p = u - n_flights
            prev_p = (p - 1) % n_planes
            depot_node = n_flights + prev_p
            last_fl = carry_in_map[p + 1] - 1
            for f1, f2 in network:
                if f1 - 1 == last_fl:
                    arcs.append((depot_node, f2 - 1))
            arcs.append((depot_node, n_flights + p))

    # deduplicate
    arcs = list(set(arcs))
    arc_idx = {a: i for i, a in enumerate(arcs)}

    # reset mask
    is_reset = np.zeros(N, dtype=int)
    for i in maint_set:
        is_reset[i] = 1
    for p in range(n_planes):
        is_reset[n_flights + p] = 1

    # allowed planes per flight (0‑based)
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    # --- decision variables ---
    # Boolean arc variables
    x = cp.boolvar(shape=len(arcs), name="x")

    # plane assignment for flights (keep for easy extraction)
    plane_flights = cp.intvar(0, n_planes - 1, shape=n_flights, name="plane")

    # plane of every node (constant for depots)
    plane_of_node = []
    for i in range(N):
        if i < n_flights:
            plane_of_node.append(plane_flights[i])
        else:
            plane_of_node.append((i - n_flights + 1) % n_planes)

    # since_maint for non‑reset flight nodes (reset nodes have constant 0)
    non_reset_flights = [i for i in range(n_flights) if not is_reset[i]]
    since_maint_non_reset = cp.intvar(0, maint_freq, shape=len(non_reset_flights), name="since_maint")
    since_maint_arr = []
    idx_map = {r: j for j, r in enumerate(non_reset_flights)}
    for i in range(N):
        if is_reset[i]:
            since_maint_arr.append(0)
        else:
            since_maint_arr.append(since_maint_non_reset[idx_map[i]])

    # ranking variables for MTZ (only for flight nodes, depots are exempt)
    rank = None          # will be built if flights exist
    if n_flights > 0:
        rank = cp.intvar(0, n_flights - 1, shape=n_flights, name="rank")

    model = cp.Model()

    # --- flow constraints ---
    # outgoing: exactly one arc per node
    for u in range(N):
        out_arcs = [x[arc_idx[(u, v)]] for (s, v) in arcs if s == u]
        if out_arcs:
            model += cp.sum(out_arcs) == 1

    # incoming: exactly one arc per node
    for v in range(N):
        in_arcs = [x[arc_idx[(u, v)]] for (u, s) in arcs if s == v]
        if in_arcs:
            model += cp.sum(in_arcs) == 1

    # --- plane consistency on each arc ---
    for (u, v), xi in zip(arcs, x):
        # if arc is chosen, then plane(v) = (plane(u) + is_depot(v)) % n_planes
        is_depot = (v >= n_flights)
        model += xi.implies(
            cp.Element(plane_of_node, v) ==
            (cp.Element(plane_of_node, u) + int(is_depot)) % n_planes
        )

    # --- can‑fly constraints (plane assignment) ---
    for f in range(n_flights):
        allowed = flight_planes[f]
        if allowed:
            model += cp.Table([plane_flights[f]], [[p] for p in allowed])

    # --- maintenance constraints (arc‑based) ---
    for (u, v), xi in zip(arcs, x):
        succ_is_reset = is_reset[v] == 1
        # if arc chosen, then since_maint[v] is either 0 (if v reset) or since_maint[u] + 1
        model += xi.implies(
            cp.IfThenElse(succ_is_reset,
                          cp.Element(since_maint_arr, v) == 0,
                          cp.Element(since_maint_arr, v) == cp.Element(since_maint_arr, u) + 1)
        )

    # redundant: if since_maint[u] == maint_freq then successor must be reset
    for u in range(N):
        out_arcs = [x[arc_idx[(u, v)]] for (s, v) in arcs if s == u]
        for xi, (_, v) in zip(out_arcs, arcs if arcs else []):
            xi_ = xi  # need proper pairing
        # iterate explicitly
    for (u, v), xi in zip(arcs, x):
        model += (cp.Element(since_maint_arr, u) == maint_freq).implies(
            xi.implies(is_reset[v] == 1)
        )

    # --- MTZ subtour elimination (only for arcs that stay within flights) ---
    if n_flights > 0:
        for (u, v), xi in zip(arcs, x):
            if u < n_flights and v < n_flights:   # both are flights
                model += xi.implies(rank[v] > rank[u])

    # --- extractor ---
    def extractor():
        # reconstruct successor from chosen arc
        succ_vals = [0] * N
        for (u, v), xi in zip(arcs, x):
            if xi.value():
                succ_vals[u] = v
        return {
            "successor": succ_vals
        }

    return model, extractor