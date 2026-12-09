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

    F = n_flights
    P = n_planes
    N = F + P

    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Candidate successors (same as baseline)
    adj = {i: set() for i in range(N)}
    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)
    for f in range(F):
        for p in range(P):
            adj[f].add(F + p)
    for p in range(P):
        prev_p = (p - 1) % P
        depot_node = F + prev_p
        last_fl = carry_in_map[p + 1]
        for t in network:
            if t[0] == last_fl:
                adj[depot_node].add(t[1] - 1)
        adj[depot_node].add(F + p)

    # Candidate predecessors, derived from adj
    preds = {v: set() for v in range(N)}
    for u in range(N):
        for v in adj[u]:
            preds[v].add(u)

    is_reset = [1 if (i >= F or i in maint_set) else 0 for i in range(N)]

    model = cp.Model()

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    pred = cp.intvar(0, N - 1, shape=N, name="pred")
    which_plane = cp.intvar(0, P - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    # Routing: single cycle, plus its dual predecessor view
    model += cp.Circuit(successor)
    model += cp.Inverse(successor, pred)

    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])
        else:
            model += cp.InDomain(successor[u], sorted(adj[u]))

    for v in range(N):
        if not preds[v]:
            model += (pred[v] != pred[v])
        else:
            model += cp.InDomain(pred[v], sorted(preds[v]))

    # Depots: fixed plane and zero counter
    for p in range(P):
        model += (which_plane[F + p] == (p + 1) % P)
        model += (since_maint[F + p] == 0)
        # Predecessor of depot F+p must be on plane p (so that plane advances to p+1)
        model += (cp.Element(which_plane, pred[F + p]) == p)

    # Flights: plane is inherited from predecessor
    for f in range(F):
        model += (cp.Element(which_plane, pred[f]) == which_plane[f])

    # can_fly as domain restrictions
    flight_planes = {f: [] for f in range(F)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(F):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(set(flight_planes[f])))

    # Maintenance counter: reset nodes are 0, others count from predecessor
    for v in range(F):
        if is_reset[v]:
            model += (since_maint[v] == 0)
        else:
            model += (since_maint[v] == cp.Element(since_maint, pred[v]) + 1)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor