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

    allowed_succ = {i: [] for i in range(N)}

    # flight -> flight
    for f1, f2 in network:
        allowed_succ[f1 - 1].append(f2 - 1)

    # flight -> depot (any flight can go to any depot)
    for f in range(n_flights):
        for p in range(n_planes):
            allowed_succ[f].append(n_flights + p)

    # depot -> flight / depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot = n_flights + prev_p
        last = carry_in_map[p + 1]          # 1‑based flight
        for f1, f2 in network:
            if f1 == last:
                allowed_succ[depot].append(f2 - 1)
        allowed_succ[depot].append(n_flights + p)

    # is_reset: node resets maintenance counter
    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)]

    # ---------- variables ----------
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")

    since_maint_list = []
    for i in range(N):
        if is_reset[i]:
            since_maint_list.append(cp.intvar(0, 0, name=f"sm{i}"))
        else:
            since_maint_list.append(cp.intvar(0, maint_freq - 1, name=f"sm{i}"))
    since_maint = cp.cpm_array(since_maint_list)

    model = cp.Model()

    # ---------- Circuit ----------
    model += cp.Circuit(successor)

    # ---------- Boolean decomposition of successor ----------
    succ_bool = {}
    for u in range(N):
        if not allowed_succ[u]:
            model += (successor[u] != successor[u])   # impossible
            continue
        bs = []
        for v in set(allowed_succ[u]):
            b = cp.boolvar(name=f"succ_{u}_{v}")
            succ_bool[(u, v)] = b
            bs.append(b)
        model += cp.sum(bs) == 1
        model += successor[u] == cp.sum([v * b for b, v in zip(bs, set(allowed_succ[u]))])

    # ---------- depot plane assignment ----------
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # ---------- plane consistency via Boolean implications ----------
    for u in range(N):
        wp_u = which_plane[u]
        for v in allowed_succ[u]:
            b = succ_bool[(u, v)]
            is_depot = 1 if v >= n_flights else 0
            # b implies wp_v == (wp_u + is_depot) % n_planes
            wp_v = which_plane[v]
            model += b.implies(wp_v == (wp_u + is_depot) % n_planes)

    # ---------- can‑fly ----------
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], set(flight_planes[f]))

    # ---------- maintenance via Boolean implications ----------
    for u in range(N):
        sm_u = since_maint[u]
        for v in allowed_succ[u]:
            b = succ_bool[(u, v)]
            sm_v = since_maint[v]
            if is_reset[v]:
                # reset: sm_v == 0
                model += b.implies(sm_v == 0)
            else:
                # increment: sm_v == sm_u + 1
                model += b.implies(sm_v == sm_u + 1)

    # ---------- extractor ----------
    def extractor():
        return {"successor": successor.value().tolist()}

    return model, extractor