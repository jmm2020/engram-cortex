"""
Merged tool registry for the engram-cortex MCP server.

Merges the TOOLS schemas and HANDLERS from the four tool modules into a
single canonical tool list and dispatch table.
"""

from . import tools_graph, tools_search, tools_system, tools_write

# Canonical tool-list order.
_TOOL_ORDER = [
    "get_recent_memories_temporal",
    "create_memory",
    "update_memory",
    "get_kafka_status",
    "hybrid_search_memories",
    # ===== GRAPH-NATIVE MEMORY TOOLS =====
    "graph_traverse_memories",
    "find_influential_memories",
    "find_community_memories",
    "find_neural_pathways",
    "get_memory_graph_context",
    "auto_create_predicted_links",
    "get_memory_detail",
    "memory_search_magma",
    # ===== OBSERVATION RETRIEVAL =====
    "get_observations",
]

_BY_NAME = {}
for _tools in (
    tools_write.TOOLS,
    tools_search.TOOLS,
    tools_graph.TOOLS,
    tools_system.TOOLS,
):
    for _t in _tools:
        _BY_NAME[_t.name] = _t

# Guard: the order list must stay in sync with the module schemas.
assert set(_BY_NAME) == set(_TOOL_ORDER), (
    f"registry tool order out of sync: "
    f"missing={set(_TOOL_ORDER) - set(_BY_NAME)}, "
    f"extra={set(_BY_NAME) - set(_TOOL_ORDER)}"
)

TOOLS = [_BY_NAME[n] for n in _TOOL_ORDER]

HANDLERS = {
    **tools_write.HANDLERS,
    **tools_search.HANDLERS,
    **tools_graph.HANDLERS,
    **tools_system.HANDLERS,
}
