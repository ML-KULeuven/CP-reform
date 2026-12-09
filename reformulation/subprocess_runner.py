"""Run a function in a child process and stop it after a time limit.

Generated models and the solver run in a child process, so a hang or a crash
cannot take the search down with it.
"""

import multiprocessing as mp
import os
from typing import Any, Callable

# Extra seconds before a child that ignores its own time limit is terminated.
PROCESS_TIMEOUT_SLACK_S = 10.0


def run_in_subprocess_with_timeout(
    *,
    entry_fn: Callable[..., None],
    entry_args: tuple,
    worker_fn: Callable[..., Any],
    worker_args: tuple,
    timeout_s: float,
    timeout_result: Any,
    crash_result: Callable[[int | None], Any],
) -> Any:
    """Run `entry_fn(queue, *entry_args)` in a child and return what it puts on the queue.

    Returns `timeout_result` when the child is still alive after the limit, and
    `crash_result(exitcode)` when it exits without a result. `worker_fn` runs
    in this process instead when REFORMULATION_INLINE_SUBPROCESS is set
    (used by the tests) or when no child process can be started.
    """
    if os.getenv("REFORMULATION_INLINE_SUBPROCESS", "").strip().lower() in ("1", "true", "yes"):
        return worker_fn(*worker_args)

    ctx = mp.get_context("spawn")
    try:
        queue = ctx.Queue(maxsize=1)
        proc = ctx.Process(target=entry_fn, args=(queue, *entry_args))
        proc.start()
    except OSError:
        return worker_fn(*worker_args)
    proc.join(float(timeout_s) + PROCESS_TIMEOUT_SLACK_S)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return timeout_result
    try:
        if not queue.empty():
            return queue.get_nowait()
    except Exception:
        pass
    return crash_result(proc.exitcode)
