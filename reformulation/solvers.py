"""Solver names. A name is a CPMpy solver, optionally with a subsolver ("name:subsolver")."""

DISPLAY_NAMES = {"ortools": "OR-Tools", "choco": "Choco"}


def solver_base_name(name: str | None) -> str:
    return str(name or "ortools").strip().lower().split(":", 1)[0] or "ortools"


def solver_display_name(name: str | None) -> str:
    base = solver_base_name(name)
    return DISPLAY_NAMES.get(base, base)


def ensure_solver_available(name: str | None) -> None:
    import cpmpy as cp

    base = solver_base_name(name)
    try:
        solver_class = cp.SolverLookup.lookup(base)
    except Exception as exc:
        raise ValueError(f"Unknown CPMpy solver '{base}': {exc}") from exc
    if not solver_class.supported():
        raise ValueError(f"CPMpy solver '{base}' is not available in this environment.")


def create_solver(model, name: str | None):
    import cpmpy as cp

    ensure_solver_available(name)
    return cp.SolverLookup.get(str(name or "ortools").strip().lower() or "ortools", model)
