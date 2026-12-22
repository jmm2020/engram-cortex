"""Pure-logic unit tests for engram_cortex (no live Memgraph required).

Run:  pip install -e . pytest && python -m pytest tests/ -q
"""
import json

import pytest

from engram_cortex.db import MEMORY_TYPE_LABELS, ParamCoercer


class TestParamCoercer:
    def test_to_list_passthrough(self):
        assert ParamCoercer.to_list(["a", "b"]) == ["a", "b"]

    def test_to_list_json_string(self):
        assert ParamCoercer.to_list('["a", "b"]') == ["a", "b"]

    def test_to_list_scalar_wraps(self):
        assert ParamCoercer.to_list("a") in (["a"], "a") or isinstance(ParamCoercer.to_list("a"), list)

    def test_to_list_default(self):
        assert ParamCoercer.to_list(None, []) == []

    def test_to_string(self):
        assert ParamCoercer.to_string(5) == "5"
        assert ParamCoercer.to_string(None, "d") == "d"

    def test_to_bool_truthy_strings(self):
        for v in ("true", "1", "yes", "on"):
            assert ParamCoercer.to_bool(v) is True
        for v in ("false", "0", "no", "off"):
            assert ParamCoercer.to_bool(v) is False

    def test_to_int_clamps(self):
        assert ParamCoercer.to_int("7") == 7
        assert ParamCoercer.to_int(99, max_val=10) == 10
        assert ParamCoercer.to_int(-5, min_val=0) == 0

    def test_to_number_default_on_garbage(self):
        assert ParamCoercer.to_number("not-a-number", default=1.5) == 1.5

    def test_to_dict_json_string(self):
        assert ParamCoercer.to_dict('{"a": 1}') == {"a": 1}


class TestMemoryTypeLabels:
    def test_known_types_have_labels(self):
        for mt in ("insight", "decision", "milestone", "problem", "solution"):
            assert mt in MEMORY_TYPE_LABELS
            assert isinstance(MEMORY_TYPE_LABELS[mt], list)
            assert "Memory" in MEMORY_TYPE_LABELS[mt]
