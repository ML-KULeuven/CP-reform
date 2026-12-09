"""Add a streamliner to the baseline model.

A streamliner is one constraint expression. It is added to `build_model` as a
`model += [...]` statement in front of the `extractor` function. The expression
comes from an LLM and runs as code, so only a restricted syntax is accepted.
"""

import ast


class StreamlinerSyntaxError(ValueError):
    pass


_BANNED_NODES = (
    ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
    ast.Lambda, ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.Delete, ast.With,
    ast.AsyncWith, ast.For, ast.AsyncFor, ast.While, ast.If, ast.Try, ast.Raise,
    ast.Assert, ast.Global, ast.Nonlocal, ast.Return, ast.Yield, ast.YieldFrom,
    ast.Await,
)
_BANNED_CALL_NAMES = {"eval", "exec", "open", "compile", "input", "__import__", "getattr", "setattr", "delattr"}
_SAFE_CALL_NAMES = {"sum", "len", "range", "all", "any", "min", "max", "enumerate", "zip", "abs"}
_SAFE_METHOD_NAMES = {"sum", "all", "any"}
_LIBRARY_NAMES = {"cp", "np"}  # every function of CPMpy and numpy may be called


def inject_streamliner(baseline_code: str, payload: str) -> str:
    """Return the baseline code with the streamliner added.

    Raises StreamlinerSyntaxError when the streamliner is not an accepted expression.
    """
    try:
        baseline_tree = ast.parse(baseline_code)
        streamliner_tree = ast.parse(_as_statement(payload))
    except SyntaxError as exc:
        raise StreamlinerSyntaxError(str(exc)) from exc
    _validate(streamliner_tree)

    build_model = next(
        (node for node in baseline_tree.body if isinstance(node, ast.FunctionDef) and node.name == "build_model"),
        None,
    )
    if build_model is None:
        raise StreamlinerSyntaxError("Baseline has no build_model function.")
    body = build_model.body
    position = next(
        (i for i, node in enumerate(body) if isinstance(node, ast.FunctionDef) and node.name == "extractor"),
        None,
    )
    if position is None:
        # Without an extractor function, the streamliner goes in front of the return statement.
        position = next((i for i, node in enumerate(body) if isinstance(node, ast.Return)), len(body))
    body[position:position] = streamliner_tree.body
    ast.fix_missing_locations(baseline_tree)
    return ast.unparse(baseline_tree) + "\n"


def _as_statement(payload: str) -> str:
    """Write the streamliner as a `model += [...]` statement; a Markdown code fence is removed."""
    text = payload.strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if text.startswith("model +="):
        return text
    return f"model += [{text.rstrip(';')}]"


def _validate(tree: ast.Module) -> None:
    if len(tree.body) != 1:
        raise StreamlinerSyntaxError("A streamliner must contain exactly one model += statement.")
    statement = tree.body[0]
    adds_to_model = (
        isinstance(statement, ast.AugAssign)
        and isinstance(statement.target, ast.Name)
        and statement.target.id == "model"
        and isinstance(statement.op, ast.Add)
    )
    if not adds_to_model:
        raise StreamlinerSyntaxError("Only an additive `model += ...` statement is allowed.")
    for node in ast.walk(statement.value):
        if isinstance(node, _BANNED_NODES):
            raise StreamlinerSyntaxError(f"Disallowed syntax: {type(node).__name__}.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise StreamlinerSyntaxError("Dunder names are not allowed.")
        if isinstance(node, ast.Name) and node.id == "model":
            raise StreamlinerSyntaxError("The existing model may only appear as the additive target.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise StreamlinerSyntaxError("Dunder attributes are not allowed.")
        if isinstance(node, ast.Call):
            _validate_call(node.func)


def _validate_call(function: ast.expr) -> None:
    """Accept a few built-ins, the functions of CPMpy and numpy, and the methods sum, all and any."""
    if isinstance(function, ast.Name):
        if function.id in _BANNED_CALL_NAMES:
            raise StreamlinerSyntaxError(f"Call to {function.id} is not allowed.")
        if function.id not in _SAFE_CALL_NAMES:
            raise StreamlinerSyntaxError(
                f"Only safe built-ins and CPMpy/numpy calls are allowed; rejected {function.id}."
            )
    elif isinstance(function, ast.Attribute):
        root = function.value
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            root = root.value
        from_library = isinstance(root, ast.Name) and root.id in _LIBRARY_NAMES
        if not from_library and function.attr not in _SAFE_METHOD_NAMES:
            raise StreamlinerSyntaxError(f"Method call {function.attr} is not allowed.")
