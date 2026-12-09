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
    carry_in_map = {int(k): int(v)
                    for k, v in (carry_in.items() if isinstance(carry_in, dict)
                                 else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Adjacency sets
    adj = {i: set() for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        for f1, f2 in network:
            if f1 == last_fl:
                adj[depot_node].add(f2 - 1)
        adj[depot_node].add(n_flights + p)

    # Allowed planes per flight
    flight_planes = {f: set() for f in range(n_flights)}
    for pl, fl in can_fly:
        flight_planes[fl - 1].add(pl - 1)

    # Reset nodes (depots + maintenance flights)
    is_reset = np.zeros(N, dtype=bool)
    for f in maint_set:
        is_reset[f] = True
    for p in range(n_planes):
        is_reset[n_flights + p] = True

    # Variables
    succ = cp.intvar(0, N - 1, shape=N, name="succ")
    pred = cp.intvar(0, N - 1, shape=N, name="pred")   # predecessor
    plane = cp.intvar(0, n_planes - 1, shape=N, name="plane")
    dist  = cp.intvar(0, maint_freq, shape=N, name="dist")

    model = cp.Model()

    # ---------- Core structure ----------
    model += cp.Circuit(succ)          # single Hamiltonian cycle
    model += cp.Inverse(succ, pred)    # channel succ ↔ pred

    # Successor domain
    for u in range(N):
        if not adj[u]:
            model += (succ[u] != succ[u])   # unsat
        else:
            model += cp.InDomain(succ[u], sorted(adj[u]))

    # Fixed depot assignments
    for p in range(n_planes):
        model += (plane[n_flights + p] == (p + 1) % n_planes)
        model += (dist[n_flights + p] == 0)

    # Can‑fly constraints
    for f, pl_set in flight_planes.items():
        if pl_set:
            model += cp.InDomain(plane[f], sorted(pl_set))

    # ---------- Transition constraints (using predecessor) ----------
    for u in range(N):
        # Plane: if u is a depot then plane increments, else stays same
        if u >= n_flights:
            model += (plane[u] == (plane[pred[u]] + 1) % n_planes)
        else:
            model += (plane[u] == plane[pred[u]])

        # Distance: reset if is_reset[u], otherwise previous distance +1
        if is_reset[u]:
            model += (dist[u] == 0)
        else:
            model += (dist[u] == dist[pred[u]] + 1)

    # ---------- Redundant constraints ----------
    # Lower bound on non‑reset flights
    for f in range(n_flights):
        if not is_reset[f]:
            model += (dist[f] >= 1)

    # Forced reset when predecessor distance reaches maximum
    for u in range(N):
        model += ((dist[pred[u]] == maint_freq)).implies(is_reset[u])

    # Global minimum number of resets (maintenance events + depots)
    total_resets = cp.sum([dist[v] == 0 for v in range(N)])
    min_resets = (n_flights + maint_freq - 1) // maint_freq
    model += (total_resets >= min_resets)

    # ---------- Extractor ----------
    def extractor():
        return {"successor": succ.value().tolist()}

    return model, extractor