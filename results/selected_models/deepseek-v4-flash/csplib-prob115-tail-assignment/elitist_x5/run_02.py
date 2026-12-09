import cpmpy as cp
import numpy as np


def build_model(data):
    """
    Tail assignment model with optimized handling for two‑option successors.
    """
    n_flights = data["n_flights"]
    n_planes = data["n_planes"]
    maint_freq = data["maint_freq"]
    network = data["network"]
    can_fly = data["can_fly"]
    carry_in = data["carry_in"]
    maint = data["maint"]

    N = n_flights + n_planes

    # Preprocessing
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # 1. Build adjacency (valid successors per node)
    adj = {i: [] for i in range(N)}

    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight -> Depot
    for f in range(n_flights):
        adj[f].extend(range(n_flights, N))

    # Depot -> Flight/Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    allowed_succ = [list(set(lst)) for lst in adj.values()]

    # 2. Decision variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # 3. Fixed plane for depots
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # 4. Depots start with since_maint = 0
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    # 5. Can-fly constraints (single-variable Table)
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    is_reset_node = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    # 6. Successor constraints per node
    for u in range(N):
        options = allowed_succ[u]
        n_opts = len(options)

        if n_opts == 0:
            model += (0 == 1)  # unsat
            continue

        if n_opts == 1:
            # Deterministic: fix successor directly
            v = options[0]
            model += (successor[u] == v)

            # Maintenance transition
            if is_reset_node[v]:
                model += (since_maint[v] == 0)
            else:
                model += (since_maint[v] == since_maint[u] + 1)

            # Plane consistency
            is_depot = int(v >= n_flights)
            next_plane = (which_plane[u] + is_depot) % n_planes
            model += (which_plane[v] == next_plane)

        elif n_opts == 2:
            # Exactly two options: single Boolean variable
            b = cp.boolvar(name=f"choice_{u}")
            v0, v1 = options[0], options[1]

            # Link successor value to Boolean
            model += b.implies(successor[u] == v1)
            model += (~b).implies(successor[u] == v0)

            # Maintenance transition (using b directly)
            if is_reset_node[v0]:
                model += (~b).implies(since_maint[v0] == 0)
            else:
                model += (~b).implies(since_maint[v0] == since_maint[u] + 1)

            if is_reset_node[v1]:
                model += b.implies(since_maint[v1] == 0)
            else:
                model += b.implies(since_maint[v1] == since_maint[u] + 1)

            # Plane consistency (using b directly)
            is_depot0 = int(v0 >= n_flights)
            next_plane0 = (which_plane[u] + is_depot0) % n_planes
            model += (~b).implies(which_plane[v0] == next_plane0)

            is_depot1 = int(v1 >= n_flights)
            next_plane1 = (which_plane[u] + is_depot1) % n_planes
            model += b.implies(which_plane[v1] == next_plane1)

        else:
            # Three or more options: one-hot encoding
            b = cp.boolvar(n_opts, name=f"succ_eq_{u}")
            model += cp.sum(b) == 1

            # Link successor variable
            model += (successor[u] == cp.sum([v * b[i] for i, v in enumerate(options)]))

            # Implications for maintenance and plane consistency
            for i, v in enumerate(options):
                if is_reset_node[v]:
                    model += b[i].implies(since_maint[v] == 0)
                else:
                    model += b[i].implies(since_maint[v] == since_maint[u] + 1)

                is_depot = int(v >= n_flights)
                next_plane = (which_plane[u] + is_depot) % n_planes
                model += b[i].implies(which_plane[v] == next_plane)

    # 7. Circuit constraint on successor
    model += cp.Circuit(successor)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor