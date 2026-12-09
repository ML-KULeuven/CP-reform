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
    value: A list where successor[i] is the index of the next node in the route after node i (0-based index).
          Nodes 0..n_flights-1 represent flights, and nodes n_flights..n_flights+n_planes-1 represent depots.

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
    Builds the tail assignment model using a Boolean adjacency matrix.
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
    maint_set = set(f - 1 for f in maint)  # 0‑based flight indices

    # 1. Adjacency lists
    adj = {i: [] for i in range(N)}          # forward adjacency
    radj = {i: [] for i in range(N)}          # reverse adjacency

    # Flight -> Flight
    for f1, f2 in network:
        u = f1 - 1
        v = f2 - 1
        adj[u].append(v)
        radj[v].append(u)

    # Flight -> Depot (any flight can go to the depot of the next plane)
    for f in range(n_flights):
        for p in range(n_planes):
            d = n_flights + p
            adj[f].append(d)
            radj[d].append(f)

    # Depot -> Flight / Depot
    for p in range(n_planes):
        prev_p = (p - 1) % n_planes
        depot_node = n_flights + prev_p

        last_fl = carry_in_map[p + 1]  # 1‑based flight
        valid_next = [t[1] - 1 for t in network if t[0] == last_fl]
        adj[depot_node].extend(valid_next)
        for v in valid_next:
            radj[v].append(depot_node)

        # Next depot in the cycle
        next_depot = n_flights + p
        adj[depot_node].append(next_depot)
        radj[next_depot].append(depot_node)

    # Deduplicate adjacency lists (important for correct sums)
    adj = {k: list(set(v)) for k, v in adj.items()}
    radj = {k: list(set(v)) for k, v in radj.items()}

    # 2. Decision variables
    # Boolean edge variables: x[u][v] = 1 iff u -> v is taken
    x = {}
    for u in range(N):
        for v in adj[u]:
            x[(u, v)] = cp.boolvar(name=f"x_{u}_{v}")

    # Plane assignment variable for each node
    which_plane = cp.intvar(0, n_planes - 1, shape=N, name="which_plane")

    # Maintenance counter variable for each node
    since_maint = cp.intvar(0, maint_freq, shape=N, name="since_maint")

    # Rank variable for each flight (used for subtour elimination)
    rank = cp.intvar(0, n_flights - 1, shape=n_flights, name="rank")

    model = cp.Model()

    # 3. Constraints

    # Fixed depot assignments
    for p in range(n_planes):
        model += (which_plane[n_flights + p] == (p + 1) % n_planes)
        model += (since_maint[n_flights + p] == 0)

    # Maintenance flights reset counter to zero
    for f in maint_set:
        model += (since_maint[f] == 0)

    # Can‑fly constraints
    flight_planes = {f: [] for f in range(n_flights)}
    for p, f in can_fly:
        flight_planes[f - 1].append(p - 1)
    for f in range(n_flights):
        if flight_planes[f]:
            model += cp.InDomain(which_plane[f], set(flight_planes[f]))

    # Outdegree: exactly one outgoing edge per node
    for u in range(N):
        if not adj[u]:
            model += (False)  # unsatisfiable
        else:
            model += cp.sum([x[(u, v)] for v in adj[u]]) == 1

    # Indegree: exactly one incoming edge per node
    for v in range(N):
        if not radj[v]:
            model += (False)
        else:
            model += cp.sum([x[(u, v)] for u in radj[v]]) == 1

    # Precompute reset mask for maintenance
    is_reset = np.array([1 if (i >= n_flights or i in maint_set) else 0 for i in range(N)])

    # Plane and maintenance consistency via reified implications on x
    for u in range(N):
        for v in adj[u]:
            cond = x[(u, v)]

            # Plane assignment
            if v >= n_flights:
                # v is a depot -> plane increments by 1 (mod n_planes)
                plane_target = (which_plane[u] + 1) % n_planes
            else:
                # v is a flight -> same plane
                plane_target = which_plane[u]
            model += cond.implies(which_plane[v] == plane_target)

            # Maintenance counter
            if is_reset[v]:
                model += cond.implies(since_maint[v] == 0)
            else:
                model += cond.implies(since_maint[v] == since_maint[u] + 1)

    # Subtour elimination: increasing rank along flight‑only edges
    for u in range(n_flights):
        for v in adj[u]:
            if v < n_flights:
                # flight -> flight edge
                model += x[(u, v)].implies(rank[u] < rank[v])

    # 4. Extractor: reconstruct successor list from solved Boolean matrix
    def extractor():
        succ = []
        for u in range(N):
            for v in adj[u]:
                if x[(u, v)].value():
                    succ.append(v)
                    break
            else:
                succ.append(-1)  # should never happen
        return {"successor": succ}

    return model, extractor