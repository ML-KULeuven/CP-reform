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

    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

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

    is_reset = [1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)]
    allowed = [sorted(set(adj[u])) for u in range(N)]

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    chain = cp.intvar(0, n_planes - 1, shape=n_flights, name="chain")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    # Boolean arc indicators for allowed arcs only
    arc = {}
    for u in range(N):
        for v in allowed[u]:
            arc[(u, v)] = cp.boolvar(name=f"arc_{u}_{v}")

    model = cp.Model()
    model += cp.Circuit(successor)

    for u in range(N):
        if not allowed[u]:
            model += (successor[u] != successor[u])
            continue
        lits = [arc[(u, v)] for v in allowed[u]]
        model += (cp.sum(lits) == 1)
        model += (successor[u] == cp.sum([v * arc[(u, v)] for v in allowed[u]]))

    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    for f in range(n_flights):
        for v in allowed[f]:
            if v >= n_flights:
                q = (v - n_flights + 1) % n_planes
                model += arc[(f, v)].implies(chain[f] == (q - 1) % n_planes)
            else:
                model += arc[(f, v)].implies(chain[v] == chain[f])

    for p in range(n_planes):
        d = n_flights + p
        tgt_plane = (p + 1) % n_planes
        for v in allowed[d]:
            if v < n_flights:
                model += arc[(d, v)].implies(chain[v] == tgt_plane)

    for u in range(N):
        for v in allowed[u]:
            if v >= n_flights:
                continue
            if is_reset[v]:
                model += arc[(u, v)].implies(since_maint[v] == 0)
            else:
                model += arc[(u, v)].implies(since_maint[v] >= since_maint[u] + 1)

    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(chain[f], sorted(set(flight_planes[f])))

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor