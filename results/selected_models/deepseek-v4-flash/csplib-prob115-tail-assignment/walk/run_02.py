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

    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    net_dict = {}
    for f1, f2 in network:
        net_dict.setdefault(f1 - 1, []).append(f2 - 1)

    # original adjacency (baseline)
    orig_adj = {i: [] for i in range(N)}
    for f in range(n_flights):
        orig_adj[f].extend(net_dict.get(f, []))
        for p in range(n_planes):
            orig_adj[f].append(n_flights + p)
    for p in range(n_planes):
        d = n_flights + ((p - 1) % n_planes)
        last_fl = carry_in_map[(p % n_planes) + 1] - 1
        orig_adj[d].extend(net_dict.get(last_fl, []))
        orig_adj[d].append(n_flights + p)

    # implied adjacency (same as previous candidate)
    implied_adj = {i: [] for i in range(N)}
    for f in range(n_flights):
        for v in net_dict.get(f, []):
            if flight_planes[f] & flight_planes[v]:
                implied_adj[f].append(v)
    for f in range(n_flights):
        allowed = flight_planes[f]
        if not allowed:
            continue
        for d in range(n_flights, N):
            depot_plane = (d - n_flights + 1) % n_planes
            if (depot_plane - 1) % n_planes in allowed:
                implied_adj[f].append(d)
    for p in range(n_planes):
        d = n_flights + ((p - 1) % n_planes)
        plane_p = (d - n_flights + 1) % n_planes
        last_fl = carry_in_map[plane_p + 1] - 1
        for v in net_dict.get(last_fl, []):
            if plane_p in flight_planes[v]:
                implied_adj[d].append(v)
        implied_adj[d].append(n_flights + p)

    # ---------- variables ----------
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # ---------- constraints ----------
    model += cp.Circuit(successor)

    # Successor adjacency
    for u in range(N):
        model += cp.InDomain(successor[u], set(orig_adj[u]))
    # Redundant implied adjacency
    for u in range(N):
        if implied_adj[u]:
            model += cp.InDomain(successor[u], set(implied_adj[u]))

    # Plane assignment for depots
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # Can‑fly Table
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], flight_planes[f])
        else:
            model += (which_plane[f] != which_plane[f])

    # Plane transition
    is_depot_arr = cp.cpm_array(np.array([i >= n_flights for i in range(N)], dtype=int))
    for u in range(N):
        succ = successor[u]
        succ_is_depot = is_depot_arr[succ]
        succ_plane = cp.Element(which_plane, succ)
        model += (succ_is_depot == 0).implies(succ_plane == which_plane[u])
        model += (succ_is_depot == 1).implies(
            succ_plane == (which_plane[u] + 1) % n_planes)

    # Maintenance propagation (baseline)
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)], dtype=int)
    is_reset_arr = cp.cpm_array(is_reset)
    for u in range(N):
        succ = successor[u]
        succ_is_reset = is_reset_arr[succ]
        succ_sm = cp.Element(since_maint, succ)
        model += (succ_is_reset == 1).implies(succ_sm == 0)
        model += (succ_is_reset == 0).implies(succ_sm == since_maint[u] + 1)

    # Explicit maintenance resets
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)
    for f in maint_set:
        model += (since_maint[f] == 0)

    # ---- New redundant constraints ----
    # 1) Non‑maintenance flights have since_maint >= 1
    for f in range(n_flights):
        if f not in maint_set:
            model += (since_maint[f] >= 1)

    # 2) If since_maint[u] == maint_freq, successor must be a reset
    for u in range(N):
        succ = successor[u]
        model += (
            ((since_maint[u] == maint_freq) & (is_reset_arr[u] == 0))
            .implies(is_reset_arr[succ] == 1)
        )

    # 3) If successor is not a reset, then since_maint[u] cannot be maint_freq
    for u in range(N):
        succ = successor[u]
        model += (
            (is_reset_arr[succ] == 0)
            .implies(since_maint[u] <= maint_freq - 1)
        )

    # ---------- extractor ----------
    def extractor():
        return {"successor": successor.value().tolist()}

    return model, extractor