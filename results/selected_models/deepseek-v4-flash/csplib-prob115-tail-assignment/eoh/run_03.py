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

    # ---------- preprocessing ----------
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # adjacency[u] = list of valid v such that u->v is allowed
    adj = {i: [] for i in range(N)}

    # flights -> flights (from network)
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # flights -> any depot
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)

    # depots -> flights / depots
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p

        last_fl = carry_in_map[p + 1]  # 1‑based flight
        # flights that can follow the carry‑in flight of plane p+1
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)

        # depot → next depot (plane flies nothing)
        adj[depot_node].append(n_flights + p)

    # fixed plane index for each depot
    depot_plane = {}
    for p in range(n_planes):
        depot = n_flights + p
        depot_plane[depot] = (p + 1) % n_planes

    # reset indicator (1 = depot or maintenance flight)
    is_reset = np.zeros(N, dtype=int)
    for i in maint_set:
        is_reset[i] = 1
    is_reset[n_flights:] = 1

    # which planes can serve each flight
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    # ---------- variables ----------
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # ---------- global circuit ----------
    model += cp.Circuit(successor)

    # ---------- allowed successors (Table) ----------
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])  # impossible node
        else:
            model += cp.Table([successor[u]], [[v] for v in set(adj[u])])

    # ---------- fixed plane for depots ----------
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # ---------- plane consistency (no Element, no modulo on variables) ----------
    for u in range(N):
        for v in set(adj[u]):
            cond = (successor[u] == v)
            if v >= n_flights:          # v is a depot
                target_plane = (depot_plane[v] - 1) % n_planes  # constant
                model += cond.implies(which_plane[u] == target_plane)
            else:                       # v is a flight
                model += cond.implies(which_plane[v] == which_plane[u])

    # ---------- can‑fly constraints ----------
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    # ---------- maintenance logic ----------
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    for u in range(N):
        for v in set(adj[u]):
            cond = (successor[u] == v)
            if is_reset[v]:
                model += cond.implies(since_maint[v] == 0)
            else:
                model += cond.implies(since_maint[v] == since_maint[u] + 1)

    # ---------- extractor ----------
    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor