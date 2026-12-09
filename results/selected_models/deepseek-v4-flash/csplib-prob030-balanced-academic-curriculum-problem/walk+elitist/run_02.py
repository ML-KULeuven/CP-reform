import cpmpy as cp
import numpy as np

def build_model(data):
    n_courses = data["n_courses"]
    n_periods = data["n_periods"]
    load_lb = data["load_per_period_lb"]
    load_ub = data["load_per_period_ub"]
    courses_lb = data["courses_per_period_lb"]
    courses_ub = data["courses_per_period_ub"]
    course_load = data["course_load"]
    prerequisite = data["prerequisite"]

    # Binary assignment matrix: X[c,p] = 1 if course c in period p
    X = cp.boolvar(shape=(n_courses, n_periods), name="X")

    # Period of each course (0-based)
    curr = cp.intvar(0, n_periods-1, shape=n_courses, name="curr")

    # Load and count per period (integer auxiliary variables)
    L = cp.intvar(0, n_courses * max(course_load), shape=n_periods, name="L")
    C = cp.intvar(0, n_courses, shape=n_periods, name="C")

    model = cp.Model()

    # Each course assigned to exactly one period
    for c in range(n_courses):
        model += cp.sum(X[c, :]) == 1

    # Channeling: curr[c] = sum(p * X[c,p])
    periods = np.arange(n_periods)
    for c in range(n_courses):
        model += curr[c] == cp.sum(periods * X[c, :])

    # Prerequisite constraints (course IDs are 1-based in data)
    for c1, c2 in prerequisite:
        model += curr[c1 - 1] < curr[c2 - 1]

    # Per‑period load definition and bounds
    for p in range(n_periods):
        model += L[p] == cp.sum(course_load[c] * X[c, p] for c in range(n_courses))
        model += L[p] >= load_lb
        model += L[p] <= load_ub

        # Per‑period count definition and bounds
        model += C[p] == cp.sum(X[:, p])
        model += C[p] >= courses_lb
        model += C[p] <= courses_ub

    def extractor():
        return {"curr": curr.value().tolist()}

    return model, extractor