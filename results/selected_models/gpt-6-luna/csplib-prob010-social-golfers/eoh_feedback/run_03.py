import cpmpy as cp


def build_model(data):
    n_weeks = data["n_weeks"]
    n_groups = data["n_groups"]
    group_size = data["group_size"]
    n_golfers = n_groups * group_size

    assign = cp.intvar(
        0, n_groups - 1,
        shape=(n_golfers, n_weeks),
        name="assign",
    )
    model = cp.Model()

    # Each group has exactly group_size golfers in every week.
    for week in range(n_weeks):
        for group in range(n_groups):
            model += cp.sum(assign[:, week] == group) == group_size

    # A Boolean records whether each golfer pair shares a group in a week.
    pairs = [
        (g1, g2)
        for g1 in range(n_golfers)
        for g2 in range(g1 + 1, n_golfers)
    ]
    meets = cp.boolvar(shape=(len(pairs), n_weeks), name="meets")

    for pair_idx, (g1, g2) in enumerate(pairs):
        for week in range(n_weeks):
            model += meets[pair_idx, week] == (
                assign[g1, week] == assign[g2, week]
            )

        # Each pair can share a group in at most one week.
        model += cp.sum(meets[pair_idx, :]) <= 1

    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor