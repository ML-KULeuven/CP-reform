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

    # --- Preprocessing ---
    carry_in_map = {int(k): int(v) for k, v in
                    (carry_in.items() if isinstance(carry_in, dict) else enumerate(carry_in, 1))}
    maint_set = set(f - 1 for f in maint)

    # Build forward adjacency (no duplicates)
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

    # Pre‑compute constants
    depot_plane = np.array([(p + 1) % n_planes for p in range(n_planes)])
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])
    is_depot = np.array([1 if i >= n_flights else 0 for i in range(N)])

    # Pre‑compute modulo lookup tables for plane consistency
    # For node v: map predecessor_plane p -> (p + is_depot[v]) % n_planes
    plane_mod_arr = [[(p + is_depot[v]) % n_planes for p in range(n_planes)] for v in range(N)]

    # --- Variables ---
    successor = cp.intvar(0, N - 1, shape=N, name="successor")
    predecessor = cp.intvar(0, N - 1, shape=N, name="predecessor")
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    model = cp.Model()

    # --- Structural constraints ---
    model += cp.Circuit(successor)
    model += cp.Inverse(successor, predecessor)

    # Valid successor domains (InDomain – lightweight)
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])  # unsatisfiable
        else:
            model += cp.InDomain(successor[u], set(adj[u]))

    # Fixed plane for depots
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == depot_plane[p])

    # Can‑fly restrictions
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], set(flight_planes[f]))

    # --- Plane consistency: nested Element (O(N)) ---
    for v in range(N):
        pred_plane = cp.Element(which_plane, predecessor[v])
        model += (which_plane[v] == cp.Element(cp.cpm_array(plane_mod_arr[v]), pred_plane))

    # --- Maintenance: predecessor‑based Element (O(N)) ---
    # Explicit resets for depots and maintenance flights
    for u in range(N):
        if is_reset[u] == 1:
            model += (since_maint[u] == 0)
        else:
            model += (since_maint[u] == cp.Element(since_maint, predecessor[u]) + 1)

    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor