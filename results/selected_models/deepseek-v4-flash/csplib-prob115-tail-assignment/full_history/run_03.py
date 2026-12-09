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

    # Preprocess carry_in and maintenance indices
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Build adjacency (identical to baseline)
    adj = {i: [] for i in range(N)}

    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight -> Depot (all depots)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)

    # Depot -> Flight/Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]  # 1-based flight
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    # Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="succ")
    plane = cp.intvar(0, n_planes - 1, shape=N, name="plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="sm")

    model = cp.Model()

    # Global circuit
    model += cp.Circuit(successor)

    # Domain restriction for successor (InDomain instead of Table)
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])  # unsat if no neighbour
        else:
            model += cp.InDomain(successor[u], set(adj[u]))

    # Fix depot properties
    for p in range(n_planes):
        d = n_flights + p
        model += (plane[d] == (p + 1) % n_planes)
        model += (since_maint[d] == 0)

    # is_reset flag
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    # --- FLIGHT NODES ---
    for u in range(n_flights):
        # Explicit implications for each possible depot successor
        for v in adj[u]:
            if v >= n_flights:  # u -> depot
                p = v - n_flights
                model += (successor[u] == v).implies(plane[u] == p)
            else:  # u -> flight
                # Merged implication for plane and maintenance
                if is_reset[v]:
                    model += (successor[u] == v).implies(
                        (plane[v] == plane[u]) & (since_maint[v] == 0)
                    )
                else:
                    model += (successor[u] == v).implies(
                        (plane[v] == plane[u]) & (since_maint[v] == since_maint[u] + 1)
                    )

    # --- DEPOT NODES ---
    for d in range(n_flights, N):
        p = d - n_flights
        next_d = n_flights + (p + 1) % n_planes
        for v in adj[d]:
            if v < n_flights:  # d -> flight
                if is_reset[v]:
                    model += (successor[d] == v).implies(
                        (plane[v] == plane[d]) & (since_maint[v] == 0)
                    )
                else:
                    model += (successor[d] == v).implies(
                        (plane[v] == plane[d]) & (since_maint[v] == 1)
                    )
            else:  # d -> next depot
                model += (successor[d] == next_d).implies(
                    (plane[next_d] == (plane[d] + 1) % n_planes) &
                    (since_maint[next_d] == 0)
                )

    # --- CAN‑FLY CONSTRAINTS (InDomain instead of Table) ---
    flight_planes = {f: set() for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].add(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(plane[f], flight_planes[f])

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor