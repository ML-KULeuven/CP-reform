"""Import a generated model file as a Python module."""

import importlib.util
import sys
from pathlib import Path

from .utils import long_path


def load_module_from_path(path: Path, module_name: str):
    """Import the file under `module_name`. Returns None when the import fails."""
    path = long_path(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module

    module_dir = str(path.parent)
    path_added = module_dir not in sys.path
    if path_added:
        sys.path.insert(0, module_dir)
    write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    except Exception:
        return None
    finally:
        sys.dont_write_bytecode = write_bytecode
        if path_added:
            sys.path.remove(module_dir)
    return module


def unload_module(module_name: str) -> None:
    sys.modules.pop(module_name, None)
