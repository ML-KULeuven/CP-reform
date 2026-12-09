import cpmpy as cp

def build_model(data):
    at_most   = data["at_most"]
    per_slots = data["per_slots"]
    demand    = data["demand"]
    requires  = data["requires"]

    n_cars    = sum(demand)
    n_options = len(at_most)
    n_types   = len(demand)

    # Group types by (requires tuple, demand) – all truly symmetric
    from collections import defaultdict
    group = defaultdict(list)
    for t in range(n_types):
        key = (tuple(requires[t]), demand[t])
        group[key].append(t)

    profiles = list(group.keys())
    n_profiles = len(profiles)
    prof_requires = [list(p[0]) for p in profiles]
    prof_demand   = [p[1] for p in profiles]                # demand per member type
    prof_total    = [len(group[p]) * p[1] for p in profiles] # total cars of profile

    # Decision variable: assign[profile][pos] = 1
    assign = cp.boolvar(shape=(n_profiles, n_cars), name="assign")

    model = cp.Model()

    # Exactly one profile per position
    for pos in range(n_cars):
        model += (cp.sum(assign[:, pos]) == 1)

    # Demand per profile
    for g in range(n_profiles):
        model += (cp.sum(assign[g, :]) == prof_total[g])

    # Sliding‑window capacity constraints – directly on the assign rows
    for o in range(n_options):
        ws = per_slots[o]
        limit = at_most[o]
        if ws == 0:
            continue
        req_prof = [g for g in range(n_profiles) if prof_requires[g][o] == 1]
        if not req_prof:
            continue
        for s in range(n_cars - ws + 1):
            model += (cp.sum(assign[req_prof, s:s+ws]) <= limit)

    def extractor():
        ass = assign.value()
        # collect positions per profile
        prof_pos = [[] for _ in range(n_profiles)]
        for p in range(n_cars):
            for g in range(n_profiles):
                if ass[g, p]:
                    prof_pos[g].append(p)
                    break
        seq = [-1] * n_cars
        for g, members in enumerate(group.values()):
            members.sort()
            d = prof_demand[g]
            poslist = sorted(prof_pos[g])
            for i, typ in enumerate(members):
                for idx in range(i * d, (i+1) * d):
                    seq[poslist[idx]] = typ
        # safety check (should not trigger)
        assert all(p != -1 for p in seq), "incomplete extraction"
        return {"sequence": seq}

    return model, extractor