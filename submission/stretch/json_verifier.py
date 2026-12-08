"""Bonus S3: Strict JSON verifier for the `net_quantity` field."""

from __future__ import annotations

import json
from typing import Any


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject JSON objects containing duplicate keys."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def verify_json_net_quantity(
    completion: str,
    expected: int,
    *,
    truncated: bool = False,
) -> float:
    """Return 1.0 iff completion is valid JSON with integer `net_quantity == expected`.

    Rejects truncated completions, duplicate keys, booleans, floats, strings,
    and missing/wrong `net_quantity`.
    """
    if truncated or not isinstance(completion, str):
        return 0.0
    text = completion.strip()
    if not text:
        return 0.0
    try:
        parsed = json.loads(text, object_pairs_hook=_no_duplicate_pairs)
    except (json.JSONDecodeError, ValueError):
        return 0.0
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return 0.0
    value = parsed["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return 0.0
    return 1.0 if value == expected else 0.0
