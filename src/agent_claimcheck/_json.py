"""JSON Lines used as evidence must have a single portable interpretation."""

from __future__ import annotations

import json
import math
from typing import Any


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate object member")
        obj[key] = value
    return obj


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def _check_depth(value: Any, depth: int = 0) -> None:
    if depth > 128:
        raise ValueError("JSON nesting exceeds 128 levels")
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list):
        return
    for item in value:
        if isinstance(item, (dict, list)):
            _check_depth(item, depth + 1)


def decode_record(raw: bytes) -> Any:
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_object,
            parse_float=_finite,
            parse_constant=_finite,
        )
        _check_depth(value)
        # The decoder accepts unpaired surrogate escapes, but they cannot be
        # written back to a UTF-8 results file. Valid pairs have been combined.
        if b"\\u" in raw:
            json.dumps(value, ensure_ascii=False).encode("utf-8")
        return value
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    except UnicodeError as exc:
        raise ValueError("invalid UTF-8 or Unicode escape") from exc
