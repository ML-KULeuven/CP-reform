"""Read the streamliners from an LLM answer."""

import json
import re


class StreamlinerParseError(ValueError):
    pass


def parse_streamliners(content: str, expected: int = 5) -> list[str]:
    """Return the streamliners of the first JSON object in the answer.

    The object must have the keys `streamliner_1` to `streamliner_<expected>`
    and no others, each with a non-empty string. Text around the object is ignored.
    """
    payload = _first_json_object(content)
    if payload is None:
        raise StreamlinerParseError("Response does not contain a JSON object.")
    keys = [f"streamliner_{index}" for index in range(1, expected + 1)]
    if set(payload) != set(keys):
        raise StreamlinerParseError(f"Expected exactly the keys {keys}.")
    values = [payload[key] for key in keys]
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise StreamlinerParseError("Every streamliner must be a non-empty string.")
    return [value.strip() for value in values]


def _first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for brace in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[brace.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None
