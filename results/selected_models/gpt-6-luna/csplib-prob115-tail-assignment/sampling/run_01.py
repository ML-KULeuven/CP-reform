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

    carry_in_map = {
        int(k): int(v)
        for k, v in (
            carry_in.items()
            if isinstance(carry_in, dict)
            else enumerate(carry_in, 1)
        )
    }
    maint_set = set(f - 1 for f in maint)

    adj = {i: set() for i in range(N)}

    for f1, f2 in network:
        adj[f1 - 1].add(f2 - 1)

    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].add(n_flights + p)

    for p in range(n_planes):
        depot_node = n_flights + ((p - 1) % n_planes)
        last_flight = carry_in_map[p + 1]
        adj[depot_node].update(
            t[1] - 1 for t in network if t[0] == last_flight
        )
        adj[depot_node].add(n_flights + p)

    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()
    model += cp.Circuit(successor)

    for u in range(N):
        targets = sorted(adj[u])
        if targets:
            model += cp.InDomain(successor[u], targets)
        else:
            # An empty successor domain makes this instance infeasible.
            model += (successor[u] != successor[u])

    for p in range(n_planes):
        model += which_plane[n_flights + p] == (p + 1) % n_planes

    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)

    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], sorted(flight_planes[f]))

    reset = [
        (i >= n_flights) or (i in maint_set)
        for i in range(N)
    ]

    for u in range(N):
        for v in adj[u]:
            arc = successor[u] == v

            # The selected successor's plane advances exactly when it is a depot.
            advance = int(v >= n_flights)
            for p in range(n_planes):
                model += (arc & (which_plane[u] == p)).implies(
                    which_plane[v] == (p + advance) % n_planes
                )

            # Maintenance count resets at reset nodes, otherwise increments.
            if reset[v]:
                model += arc.implies(since_maint[v] == 0)
            else:
                model += arc.implies(since_maint[v] == since_maint[u] + 1)

    for p in range(n_planes):
        model += since_maint[n_flights + p] == 0

    def extractor():
        return {"successor": successor.value().tolist()}

    return model, extractor