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

    # Preprocess carry_in
    if isinstance(carry_in, dict):
        carry_in_map = {int(k): int(v) for k, v in carry_in.items()}
    else:
        carry_in_map = {i + 1: int(v) for i, v in enumerate(carry_in)}
    maint_set = set(f - 1 for f in maint)

    # --- adjacency (successor domain) ---
    adj = {i: [] for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    for f in range(n_flights):
        adj[f].extend(n_flights + p for p in range(n_planes))
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot = n_flights + prev_p
        last_fl = carry_in_map[p + 1] - 1
        for f1, f2 in network:
            if f1 - 1 == last_fl:
                adj[depot].append(f2 - 1)
        adj[depot].append(n_flights + p)

    # Predecessor candidate sets (reverse adjacency)
    pred_cand = {v: [] for v in range(N)}
    for u, lst in adj.items():
        for v in lst:
            pred_cand[v].append(u)

    # --- constants ---
    is_reset = np.zeros(N, dtype=int)
    is_reset[n_flights:] = 1                     # depots are reset
    for m in maint_set:
        is_reset[m] = 1                          # maintenance flights are reset

    # --- variables ---
    successor   = cp.intvar(0, N - 1, shape=N, name="successor")
    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # --- core structure ---
    model += cp.Circuit(successor)
    model += cp.Inverse(successor, predecessor)

    # successor / predecessor domains
    for u in range(N):
        if not adj[u]:
            model += False
        else:
            model += cp.InDomain(successor[u], adj[u])
    for v in range(N):
        if not pred_cand[v]:
            model += False
        else:
            model += cp.InDomain(predecessor[v], pred_cand[v])

    # --- fix depot initial states ---
    for p in range(n_planes):
        d = n_flights + p
        model += (which_plane[d] == (p + 1) % n_planes)
        model += (since_maint[d] == 0)

    # --- transition constraints (using predecessor directly) ---
    # For each node v (including depots, which we already fixed, but constraints
    # are harmless because predecessor of depots will force consistency)
    for v in range(N):
        pred = predecessor[v]

        # Plane assignment: plane increments when entering a depot
        is_depot = (v >= n_flights) * 1
        model += (which_plane[v] == (which_plane[pred] + is_depot) % n_planes)

        # Maintenance counter
        if v in maint_set or v >= n_flights:   # reset node
            model += (since_maint[v] == 0)
        else:
            model += (since_maint[v] == since_maint[pred] + 1)
            # Prevent counter exceeding maint_freq (already bounded by domain)
            model += (since_maint[pred] < maint_freq)

    # --- can‑fly restrictions ---
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f, plist in flight_planes.items():
        if plist:
            model += cp.InDomain(which_plane[f], plist)

    # --- extractor ---
    def extractor():
        return {"successor": successor.value().tolist()}

    return model, extractor