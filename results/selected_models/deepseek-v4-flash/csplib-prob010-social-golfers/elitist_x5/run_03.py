import numpy as np
import cpmpy as cp
from cpmpy.expressions.utils import all_pairs


def build_model(data):
    """
    Social Golfers – one fixed week, Boolean meeting variables for unconstrained pairs.
    Input: dict with keys "n_weeks", "n_groups", "group_size".
    Returns: (cp.Model, extractor function returning {"assign": list of lists})
    """
    n_weeks   = data["n_weeks"]
    n_groups  = data["n_groups"]
    group_size = data["group_size"]

    n_golfers = n_groups * group_size
    golfers   = np.arange(n_golfers)
    weeks     = np.arange(n_weeks)
    groups    = np.arange(n_groups)

    assign = cp.intvar(0, n_groups - 1, shape=(n_golfers, n_weeks), name="assign")
    model = cp.Model()

    # ---------- Fix week 0 (canonical partition) ----------
    for i in range(n_golfers):
        model += assign[i, 0] == i // group_size

    # Pre‑compute which pairs meet in week 0
    w0_group = np.array([i // group_size for i in range(n_golfers)])
    together_week0 = set()
    for g in groups:
        members = np.where(w0_group == g)[0]
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                together_week0.add((members[a], members[b]))

    later_weeks = np.arange(1, n_weeks) if n_weeks > 1 else []
    pairs = list(all_pairs(golfers))

    # Build mapping from pair to index for Boolean variable creation
    pair_to_idx = {pair: idx for idx, pair in enumerate(pairs)}
    # Booleans only for pairs that do NOT meet in week 0
    active_pairs = [p for p in pairs if p not in together_week0]
    n_active = len(active_pairs)

    if n_weeks > 1:
        meet = cp.boolvar(shape=(n_active, n_weeks - 1), name="meet")
        # meet_week_idx maps later_weeks[w_idx] to 0..n_weeks-2
        for j, (g1, g2) in enumerate(active_pairs):
            for w_idx, w in enumerate(later_weeks):
                model += meet[j, w_idx] == (assign[g1, w] == assign[g2, w])
            model += cp.sum(meet[j, :]) <= 1

    # ----- Pairs that already met in week 0 -> never again -----
    for g1, g2 in together_week0:
        for w in later_weeks:
            model += assign[g1, w] != assign[g2, w]

    # ---------- Group size constraints ----------
    for gr in groups:
        for w in weeks:
            model += cp.sum(assign[:, w] == gr) == group_size

    # ---------- Extractor ----------
    def extractor():
        return {"assign": assign.value().tolist()}

    return model, extractor