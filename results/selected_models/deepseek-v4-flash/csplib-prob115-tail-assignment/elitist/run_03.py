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

    # ---------- Preprocessing ----------
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = {f - 1 for f in maint}

    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    adj = {i: [] for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    for f in range(n_flights):
        for p in flight_planes[f]:
            adj[f].append(n_flights + p)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        for f1, f2 in network:
            if f1 == last_fl:
                adj[depot_node].append(f2 - 1)
        adj[depot_node].append(n_flights + p)

    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)]

    # ---------- Decision variables ----------
    # Integer successor (used only with Circuit)
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    # Binary successor choices for nodes with multiple outgoing edges
    succ_bin = {}
    # Binary plane assignment (one‑hot for every node)
    b = cp.boolvar((N, n_planes), name="b")
    # Maintenance counter (small domain)
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()
    model += cp.Circuit(successor)

    # ---------- One‑hot for all nodes ----------
    for u in range(N):
        model += cp.sum(b[u, :]) == 1

    # ---------- Depots get fixed plane ----------
    for p in range(n_planes):
        start_depot = n_flights + ((p - 1) % n_planes)
        # Depot (p-1) is served by plane p (see problem definition)
        model += b[start_depot, p] == 1

    # ---------- Can‑fly: forbid disallowed planes ----------
    for f in range(n_flights):
        allowed = set(flight_planes[f])
        for p in range(n_planes):
            if p not in allowed:
                model += b[f, p] == 0

    # ---------- Successor choices and consistency ----------
    for u in range(N):
        if not adj[u]:
            model += False
            continue
        if len(adj[u]) == 1:
            v = adj[u][0]
            # single successor – fix integer and propagate plane
            model += (successor[u] == v)
            for p in range(n_planes):
                if v >= n_flights:   # depot
                    target_p = (p + 1) % n_planes
                else:
                    target_p = p
                model += b[u, p].implies(b[v, target_p])
            # maintenance propagation
            if is_reset[v]:
                model += (since_maint[v] == 0)
            else:
                model += (since_maint[v] == since_maint[u] + 1)
        else:
            # multiple successors – binary variables
            k_max = len(adj[u])
            succ_bin[u] = cp.boolvar(k_max, name=f"succ_{u}")
            model += cp.sum(succ_bin[u]) == 1
            # link to integer successor
            model += (successor[u] == cp.sum([adj[u][k] * succ_bin[u][k] for k in range(k_max)]))

            for k, v in enumerate(adj[u]):
                # plane consistency for this edge
                for p in range(n_planes):
                    if v >= n_flights:
                        target_p = (p + 1) % n_planes
                    else:
                        target_p = p
                    model += (succ_bin[u][k] & b[u, p]).implies(b[v, target_p])
                # maintenance propagation
                if is_reset[v]:
                    model += succ_bin[u][k].implies(since_maint[v] == 0)
                else:
                    model += succ_bin[u][k].implies(since_maint[v] == since_maint[u] + 1)

    # ---------- Extractor ----------
    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor