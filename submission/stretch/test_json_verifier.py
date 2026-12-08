"""Tests for Bonus S3 strict JSON verifier."""

from __future__ import annotations

from submission.stretch.json_verifier import verify_json_net_quantity


def test_valid_json_net_quantity() -> None:
    assert verify_json_net_quantity('{"net_quantity": 135}', 135) == 1.0
    assert verify_json_net_quantity('  {"net_quantity": -12}  ', -12) == 1.0


def test_rejects_duplicate_keys() -> None:
    assert verify_json_net_quantity('{"net_quantity": 0, "net_quantity": 135}', 135) == 0.0


def test_rejects_bool_even_when_equal_to_0_or_1() -> None:
    assert verify_json_net_quantity('{"net_quantity": true}', 1) == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', 0) == 0.0


def test_rejects_wrong_value_float_string_and_truncated() -> None:
    assert verify_json_net_quantity('{"net_quantity": 134}', 135) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135.0}', 135) == 0.0
    assert verify_json_net_quantity('{"net_quantity": "135"}', 135) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', 135, truncated=True) == 0.0
    assert verify_json_net_quantity('{"other": 135}', 135) == 0.0
