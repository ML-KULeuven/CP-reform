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

    # ---------- Preprocessing ----------
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    adj = {i: [] for i in range(N)}
    # Flight -> flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)
    # Flight -> any depot
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)
    # Depot -> flights (carry-in based) and next depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p
        last_fl = carry_in_map[p + 1]
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        adj[depot_node].append(n_flights + p)

    # Node properties
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    # ---------- Variables ----------
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # ---------- Global circuit ----------
    model += cp.Circuit(successor)

    # ---------- Domain of successor ----------
    for u in range(N):
        if len(adj[u]) == 1:
            # Forced successor – unit propagation
            model += (successor[u] == adj[u][0])
        elif not adj[u]:
            model += (successor[u] != successor[u])   # unsatisfiable
        else:
            model += cp.InDomain(successor[u], set(adj[u]))

    # ---------- Fixed values ----------
    # Depots: fixed plane and zero since_maint
    for p in range(n_planes):
        depot = n_flights + p
        model += (which_plane[depot] == (p + 1) % n_planes)
        model += (since_maint[depot] == 0)
    # Maintenance flights: zero since_maint
    for f in maint_set:
        model += (since_maint[f] == 0)

    # ---------- Can‑fly restrictions ----------
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], set(flight_planes[f]))

    # ---------- Transition constraints (merged implications) ----------
    for u in range(N):
        # Pre‑compute constants that depend only on u
        u_plane = which_plane[u]
        u_sm = since_maint[u]

        for v in adj[u]:
            cond = (successor[u] == v)

            # Plane equality: if v is a depot, plane changes, else same plane
            if v >= n_flights:
                plane_eq = (which_plane[v] == (u_plane + 1) % n_planes)
            else:
                plane_eq = (which_plane[v] == u_plane)

            # Maintenance equality
            if is_reset[v] == 1:          # v is a reset node
                maint_eq = (since_maint[v] == 0)
            else:
                # if u is a reset node, u_sm is fixed to 0
                if is_reset[u] == 1:
                    maint_eq = (since_maint[v] == 1)
                else:
                    maint_eq = (since_maint[v] == u_sm + 1)

            # Single implication per edge
            model += cond.implies(plane_eq & maint_eq)

    # ---------- Extractor ----------
    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor