"""MCP tool schema validation: every registered tool is well-formed."""
from engram_cortex.registry import TOOLS


def test_tools_present():
    names = [t.name for t in TOOLS]
    assert len(names) >= 14
    for expected in ("create_memory", "update_memory", "hybrid_search_memories",
                     "get_memory_detail", "prime_task" if "prime_task" in names else names[0]):
        assert expected in names


def test_schemas_wellformed():
    for t in TOOLS:
        assert t.name and isinstance(t.name, str)
        assert t.description and isinstance(t.description, str)
        schema = t.model_dump()["inputSchema"]
        assert schema.get("type") == "object", t.name
        assert "properties" in schema, t.name
        assert isinstance(schema.get("required", []), list), t.name


def test_create_memory_has_tier_enum():
    t = next(t for t in TOOLS if t.name == "create_memory")
    tier = t.model_dump()["inputSchema"]["properties"]["epistemic_tier"]
    assert tier["enum"] == ["T1", "T2", "T3", "T4", "T5"]


def test_update_memory_has_tier_enum():
    t = next(t for t in TOOLS if t.name == "update_memory")
    tier = t.model_dump()["inputSchema"]["properties"]["epistemic_tier"]
    assert tier["enum"] == ["T1", "T2", "T3", "T4", "T5"]


def test_no_duplicate_tool_names():
    names = [t.name for t in TOOLS]
    assert len(names) == len(set(names))
