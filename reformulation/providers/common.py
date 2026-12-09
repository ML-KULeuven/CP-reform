import time
from typing import Any


def to_raw_payload(response: Any) -> Any:
    if response is None:
        return None
    for attr in ("model_dump", "dict"):
        fn = getattr(response, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    if hasattr(response, "__dict__"):
        return dict(response.__dict__)
    return str(response)


def retry_call(create_fn, max_retries: int, overall_timeout_s: float | None = None):
    attempts = max(1, int(max_retries) + 1)
    started_at = time.perf_counter()
    for attempt in range(attempts):
        try:
            return create_fn()
        except Exception as exc:
            elapsed_s = time.perf_counter() - started_at
            if attempt == attempts - 1 or not is_transient_error(exc):
                raise
            if overall_timeout_s is not None and elapsed_s >= float(overall_timeout_s):
                raise
            sleep_s = min(10.0, 1.5 * (2 ** attempt))
            if overall_timeout_s is not None:
                remaining_s = float(overall_timeout_s) - elapsed_s
                if remaining_s <= 0:
                    raise
                sleep_s = min(sleep_s, remaining_s)
            time.sleep(sleep_s)


def is_transient_error(exc: Exception) -> bool:
    text = str(exc).lower()
    transient_markers = (
        "timeout",
        "temporarily",
        "rate limit",
        "overloaded",
        "connection reset",
        "connection aborted",
        "503",
        "502",
        "504",
    )
    return any(marker in text for marker in transient_markers)


def first_choice_message(response: Any):
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    return getattr(choices[0], "message", None)


def extract_usage_int(usage: Any, raw_payload: Any, *paths: tuple[str, ...]) -> int | None:
    for path in paths:
        value = _get_path_attr(usage, path)
        if value is None and isinstance(raw_payload, dict):
            value = _get_path_dict(raw_payload.get("usage") or {}, path)
        if value is not None:
            return int(value)
    return None


def prompt_cache_miss_tokens(prompt_tokens: int | None, hit_tokens: int | None, miss_tokens: int | None) -> int | None:
    if miss_tokens is not None:
        return int(miss_tokens)
    if hit_tokens is None:
        return None
    if prompt_tokens is None:
        return None
    return max(0, int(prompt_tokens) - int(hit_tokens))


def _get_path_attr(value: Any, path: tuple[str, ...]) -> Any:
    cursor = value
    for part in path:
        if cursor is None:
            return None
        cursor = getattr(cursor, part, None)
    return cursor


def _get_path_dict(value: Any, path: tuple[str, ...]) -> Any:
    cursor = value
    for part in path:
        if not isinstance(cursor, dict):
            return None
        cursor = cursor.get(part)
    return cursor
