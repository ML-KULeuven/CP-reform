import cpmpy as cp

def build_model(data):
    """
    Car sequencing with boolean assignment, sliding‑window capacity,
    removal of zero‑demand types, merging of identical types,
    and first‑car symmetry.
    """
    # 1. Unpack parameters
    at_most   = data["at_most"]
    per_slots = data["per_slots"]
    demand    = data["demand"]
    requires  = data["requires"]

    # 2. Identify zero‑demand types and remove them
    nonzero_idx = [t for t, d in enumerate(demand) if d > 0]
    if not nonzero_idx:
        # No cars to sequence
        model = cp.Model()
        def extractor():
            return {"sequence": []}
        return model, extractor

    # 3. Merge types with identical requirement patterns
    from collections import defaultdict
    pattern_to_types = defaultdict(list)
    for t in nonzero_idx:
        pat = tuple(requires[t])
        pattern_to_types[pat].append(t)

    # Build merged type list: each merged type gets a list of original types and total demand
    merged_types = []          # list of (pattern_tuple, list_of_orig_type_ids, total_demand)
    for pat, orig_list in pattern_to_types.items():
        total = sum(demand[t] for t in orig_list)
        merged_types.append((pat, sorted(orig_list), total))

    n_merged = len(merged_types)
    # Map from original type (nonzero) to merged index
    orig_to_merged = {}
    for m, (_, orig_list, _) in enumerate(merged_types):
        for t in orig_list:
            orig_to_merged[t] = m

    # 4. Derived parameters for merged problem
    n_cars    = sum(demand)   # total cars (unchanged)
    n_options = len(at_most)

    # 5. Decision Variables: assign[pos, merged_type] = 1 iff car at pos is of this merged type
    assign = cp.boolvar(shape=(n_cars, n_merged), name="assign")

    # 6. Build model
    model = cp.Model()

    # Exactly one merged type per position
    for p in range(n_cars):
        model += cp.sum(assign[p, :]) == 1

    # Demand satisfaction per merged type (column sums)
    for m in range(n_merged):
        model += cp.sum(assign[:, m]) == merged_types[m][2]  # total demand

    # Capacity constraints (sliding windows over assign)
    for o in range(n_options):
        window_size = per_slots[o]
        # Which merged types require option o?
        req_merged = [m for m, (pat, _, _) in enumerate(merged_types) if pat[o] == 1]
        if not req_merged:
            continue
        for s in range(n_cars - window_size + 1):
            model += cp.sum(assign[s:s+window_size, req_merged]) <= at_most[o]

    # Symmetry break: first car to the merged type that contains original type 0 (if type 0 had demand)
    if 0 in nonzero_idx:
        m0 = orig_to_merged[0]
        model += assign[0, m0] == 1

    # 7. Extractor – expand merged types back to original type IDs
    # Precompute expansion lists: for each merged type, a list of original type IDs repeated according to their demands
    expansion = []   # list of lists, expansion[m] = list of original type IDs (in order) for that merged type
    for (_, orig_list, total) in merged_types:
        seq = []
        for t in orig_list:
            seq.extend([t] * demand[t])
        expansion.append(seq)

    # Track how many cars of each original type have been placed so far
    used_orig = [0] * len(demand)   # only for nonzero types actually

    def extractor():
        seq = []
        val = assign.value()
        used = [0] * len(demand)   # local counter for this solution
        for p in range(n_cars):
            for m in range(n_merged):
                if val[p, m]:
                    # Pick the next unused original type from this merged type's expansion list
                    # The expansion list is already ordered, and we have used counts per original type
                    # Actually we need to pick from expansion[m] in order, skipping those already used? 
                    # But since expansion[m] has exactly total demand duplicates, and we will assign exactly total cars of merged type,
                    # we can simply pop from a list that we clone.
                    # Simpler: precompute a static list for each merged type; then during extraction iterate through p and assign.
                    # Let's implement with a static mapping: car index -> original type determined by order in merged assignment.
                    # But the assignment matrix does not give order within same merged type.
                    # So we need to assign the cars of a merged type to original types arbitrarily, as long as each original type gets its demand.
                    # Since all original types in a merged group have identical requirements, any assignment works.
                    # We'll maintain a position pointer for each merged type.
                    # We'll use a function closure to track pointers.
                    # For simplicity, create a list of counters for each merged type.
                    pass
        # Better: Use a per-merged-type pointer that increments each time we assign a car of that merged type.
        # We'll implement inside extractor using local mutable state.
        # But extractor is called once after solve, so we can compute directly.
        seq = []
        # Build list of original type for each merged type in order of appearance from expansion lists
        # Create queues for each merged type
        queues = [list(exp) for exp in expansion]   # copy
        for p in range(n_cars):
            for m in range(n_merged):
                if val[p, m]:
                    # pop first element from queue[m]
                    orig_t = queues[m].pop(0)
                    seq.append(orig_t)
                    break
        return {"sequence": seq}

    return model, extractor