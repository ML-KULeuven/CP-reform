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

    # Preprocess maintenance set and carry-in map (offset to 0‑based)
    maint_set = set(f - 1 for f in maint)
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}

    # ---------- Build adjacency list (same as baseline) ----------
    adj = {i: [] for i in range(N)}

    # Flight → Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight → Depot (any depot is allowed)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)

    # Depot → Flight / Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]          # 1‑based flight number
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)  # Depot → next depot

    # Permanent indicator: is a node a reset point?
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    # ---------- Decision variables ----------
    successor   = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # ---------- Core constraints ----------
    model += cp.Circuit(successor)

    # Fixed plane indices for depots (same as baseline)
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # Maintenance counter starts at 0 for depots (redundant but safe)
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)

    # ---------- Arc decomposition ----------
    for u in range(N):
        succ_list = adj[u]

        if len(succ_list) == 0:
            # No outgoing arc → model unsatisfiable
            model += (successor[u] != successor[u])
            continue

        if len(succ_list) == 1:
            v = succ_list[0]
            # Direct assignment (no indicator needed)
            model += (successor[u] == v)

            # Maintenance propagation
            if is_reset[v]:
                model += (since_maint[v] == 0)
            else:
                model += (since_maint[v] == since_maint[u] + 1)

            # Plane propagation
            if v >= n_flights:
                model += (which_plane[v] == (which_plane[u] + 1) % n_planes)
            else:
                model += (which_plane[v] == which_plane[u])
        else:
            # Multiple alternatives → create one Boolean indicator per arc
            n_alt = len(succ_list)
            succ_eq = cp.boolvar(shape=n_alt, name=f"succ_eq_{u}")

            # Exactly one indicator true
            model += (cp.sum(succ_eq) == 1)

            # Link successor to the chosen indicator
            model += (successor[u] == cp.sum(succ_list[i] * succ_eq[i] for i in range(n_alt)))

            # Reified constraints for each possible successor
            for i, v in enumerate(succ_list):
                # Maintenance
                if is_reset[v]:
                    model += succ_eq[i].implies(since_maint[v] == 0)
                else:
                    model += succ_eq[i].implies(since_maint[v] == since_maint[u] + 1)

                # Plane
                if v >= n_flights:
                    model += succ_eq[i].implies(which_plane[v] == (which_plane[u] + 1) % n_planes)
                else:
                    model += succ_eq[i].implies(which_plane[v] == which_plane[u])

    # ---------- Can‑fly constraints ----------
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[int(f) - 1].append(int(p) - 1)

    for f in range(n_flights):
        allowed = flight_planes[f]
        if allowed:
            # Table constraint over the plane variable of this flight
            model += cp.Table([which_plane[f]], [[p] for p in allowed])

    # ---------- Extractor ----------
    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor