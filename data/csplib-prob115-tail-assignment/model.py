import cpmpy as cp
import numpy as np


def build_model(data):
    """
    --- Problem description ---
    Assign flights to aircraft tails subject to connectivity and maintenance
    constraints. Each plane follows a feasible route through the flight network,
    maintenance is enforced at required points, and each flight is served by one plane.

    --- JSON solution format ---
    key: "successor"
    value: A list where successor[i] is the index of the next node in the route after node i (0-based index). Nodes 0..n_flights-1 represent flights, and nodes n_flights..n_flights+n_planes-1 represent depots. The route for each plane starts at its corresponding depot and follows the successor links until it returns to a depot.
    Example solution JSON output can be found in the extractor function.

    --- Input data format (JSON) ---
    {
        "n_flights": int,
        "n_planes": int,
        "maint_freq": int,
        "network": [[int,int]],
        "can_fly": [[int,int]],
        "carry_in": {str:int} or [int],
        "maint": [int]
    }

    -----------------------------------------
    Builds the tail assignment model.
    1. Unpacks the input data.
    2. Defines decision variables and adds constraints to the model.
    3. Returns the model and an extractor function to retrieve the solution after solving.
    -----------------------------------------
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

    # 1. Adjacency Logic (Pre-calculate valid successors)
    # adjacency[u] = list of valid 'v' such that u->v is allowed
    adj = {i: [] for i in range(N)}

    # Flight -> Flight
    for f1, f2 in network:
        adj[f1 - 1].append(f2 - 1)

    # Flight -> Depot (Any flight can go to corresponding plane's end-depot)
    for f in range(n_flights):
        for p in range(n_planes):
            adj[f].append(n_flights + p)

    # Depot -> Flight/Depot (Depot p connects to Plane p+1's start)
    for p in range(n_planes):  # p is index 0..n_planes-1

        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p

        last_fl = carry_in_map[p + 1]  # 1-based flight
        # Valid next flights for plane p
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)

        # Valid next depot (if plane flies nothing): D_{p-1} -> D_p
        adj[depot_node].append(n_flights + p)

    # 2. Variables
    successor = cp.intvar(0, N - 1, shape=N, name="successor")  # successor[u] = v means u->v in the route, nodes 0..n_flights-1 are flights, n_flights..N-1 are depots
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")  # which_plane[u] = p means node u is served by plane p
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")  # since_maint[u] = number of flights since last maintenance at node u (resets at depots and maint flights)

    model = cp.Model()

    # 3. Constraints
    model += cp.Circuit(successor)

    # Valid Successors
    for u in range(N):
        if not adj[u]:
            model += (successor[u] != successor[u])  # Fail if no path
        else:
            # successor[u] must be in the list adj[u]
            model += cp.Table([successor[u]], [[v] for v in set(adj[u])])

    # Plane Assignment Logic
    # D_p is assigned to plane p+1 (modulo)
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)

    # Consistency: if u->v, plane changes only if v is a Depot
    # next_plane = (curr_plane + 1) if target is depot else curr_plane
    for u in range(N):
        succ = successor[u]
        is_depot = (succ >= n_flights)
        model += (cp.Element(which_plane, succ) == (which_plane[u] + is_depot) % n_planes)

    # Can Fly Constraints
    # Pre-calculate allowed planes per flight
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)

    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.Table([which_plane[f]], [[p] for p in flight_planes[f]])

    # Maintenance Logic
    # Maintenance resets at Depots OR maint_set flights
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    for u in range(N):
        succ = successor[u]
        # if next node is reset -> since_maint[next] == 0
        # else -> since_maint[next] == since_maint[u] + 1

        # We use Element to get properties of the 'succ' variable
        succ_is_reset = cp.cpm_array(is_reset)[succ]
        succ_sm = cp.Element(since_maint, succ)

        model += (succ_is_reset == 1).implies(succ_sm == 0)
        model += (succ_is_reset == 0).implies(succ_sm == since_maint[u] + 1)

    # Ensure start nodes (depots) are considered "reset" (0 since maint)
    # This is covered by the loop above (reset at depots), but explicitly:
    for p in range(n_planes):
        model += (since_maint[n_flights + p] == 0)
    
    def extractor():
        return {
            "successor": successor.value().tolist()
        }

    return model, extractor
