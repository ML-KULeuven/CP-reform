import cpmpy as cp
import numpy as np

def build_model(data):
    # 1. Unpack parameters
    at_most = data["at_most"]
    per_slots = data["per_slots"]
    demand = data["demand"]
    requires = data["requires"]  # list of lists (n_types × n_options)

    # 2. Group car types by their option requirements (pattern)
    # pattern: tuple of options (0/1)
    pattern_to_types = {}  # pattern -> list of type indices
    type_to_pattern_idx = [None] * len(demand)

    for t, req in enumerate(requires):
        pat = tuple(req)
        if pat not in pattern_to_types:
            pattern_to_types[pat] = []
        pattern_to_types[pat].append(t)

    # Build pattern list with total demand and per-type demand list
    patterns = []
    pat_total_demands = []
    pat_type_lists = []
    for pat, types in pattern_to_types.items():
        patterns.append(pat)
        total = sum(demand[t] for t in types)
        pat_total_demands.append(total)
        pat_type_lists.append(types)
        for t in types:
            type_to_pattern_idx[t] = len(patterns) - 1

    n_patterns = len(patterns)
    n_cars = sum(demand)
    n_options = len(at_most)

    # 3. Decision variables: assign_pattern[pat][pos] = 1 if position pos gets pattern pat
    assign_pattern = cp.boolvar(shape=(n_patterns, n_cars), name="assign_pattern")

    model = cp.Model()

    # One pattern per position
    model += [cp.sum(assign_pattern[:, p]) == 1 for p in range(n_cars)]

    # Demand per pattern
    model += [cp.sum(assign_pattern[pat_idx, :]) == pat_total_demands[pat_idx] for pat_idx in range(n_patterns)]

    # Capacity constraints: sliding window per option
    for o in range(n_options):
        for s in range(n_cars - per_slots[o] + 1):
            window_expr = cp.sum([
                patterns[pat_idx][o] * assign_pattern[pat_idx, p]
                for pat_idx in range(n_patterns)
                for p in range(s, s + per_slots[o])
            ])
            model += (window_expr <= at_most[o])

    # 4. Extractor: map pattern positions back to original car types
    def extractor():
        assign_val = assign_pattern.value()
        # Collect positions for each pattern
        pattern_positions = {pat_idx: [] for pat_idx in range(n_patterns)}
        for p in range(n_cars):
            pat_idx = np.flatnonzero(assign_val[:, p] == 1)[0]
            pattern_positions[pat_idx].append(p)

        # For each pattern, assign its positions to specific types in fixed order
        sequence = [None] * n_cars
        for pat_idx, pat in enumerate(patterns):
            types = pat_type_lists[pat_idx]
            pos_list = pattern_positions[pat_idx]  # already in increasing p order
            type_idx = 0
            remaining_demand = demand[types[type_idx]]
            for pos in pos_list:
                sequence[pos] = types[type_idx]
                remaining_demand -= 1
                if remaining_demand == 0 and type_idx + 1 < len(types):
                    type_idx += 1
                    remaining_demand = demand[types[type_idx]]
        return {"sequence": sequence}

    return model, extractor