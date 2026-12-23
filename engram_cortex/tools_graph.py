"""
Graph tools for the engram-cortex MCP server: graph_traverse_memories,
find_influential_memories, find_community_memories, find_neural_pathways,
get_memory_graph_context. Handlers receive their per-launch dependencies
via GraphContext.
"""

import json
import time

import mcp.types as types

from .db import ParamCoercer

# Max result size annotation for Claude Code v2.1.91+ (up to 500K allowed)
_RESULT_META = {"anthropic/maxResultSizeChars": 200000}


class GraphContext:
    """Per-launch dependencies for the graph handlers (no closures).

    Bundles the objects the handlers used to read from the enclosing
    main() scope: the Memgraph wrapper and the optional event publisher
    coroutine.
    """

    def __init__(self, db, publish_event):
        self.db = db
        self.publish_event = publish_event


# Tool schemas

TOOLS = [
    types.Tool(
        name="graph_traverse_memories",
        description="""Traverse the memory graph to find related memories through semantic relationships.

Walks SEMANTIC_SIMILARITY edges and typed neural pathways (NEURAL_SIMILAR, TECHNICAL_SYNAPSE,
MILESTONE_PATHWAY, WISDOM_BRIDGE, SOLUTION_CHAIN).

Examples:
- Find related memories: graph_traverse_memories(memory_id="memgraph_20260118_...", depth=2)
- Specific pathways: graph_traverse_memories(memory_id="...", relationship_types=["SEMANTIC_SIMILARITY", "WISDOM_BRIDGE"])
- High similarity only: graph_traverse_memories(memory_id="...", min_similarity=0.8)

Returns: Connected memories with relationship type, similarity score, and path information.""",
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "Starting memory ID to traverse from"},
                "depth": {
                    "type": ["integer", "string"],
                    "description": "Maximum traversal depth (hops)",
                    "default": 2,
                },
                "relationship_types": {
                    "type": ["array", "string"],
                    "description": "Relationship types to traverse. Accepts array or JSON string.",
                    "default": [
                        "SEMANTIC_SIMILARITY",
                        "NEURAL_SIMILAR",
                        "TECHNICAL_SYNAPSE",
                        "WISDOM_BRIDGE",
                        "SOLUTION_CHAIN",
                    ],
                },
                "min_similarity": {
                    "type": ["number", "string"],
                    "description": "Minimum similarity threshold for edges",
                    "default": 0.5,
                },
                "limit": {
                    "type": ["integer", "string"],
                    "description": "Maximum results to return",
                    "default": 20,
                },
            },
            "required": ["memory_id"],
        },
    ),
    types.Tool(
        name="find_influential_memories",
        description="""Find the most influential memories using PageRank scores.

Leverages the pre-computed PageRank scores from MAGE graph algorithms to find memories
that are central/influential in the knowledge graph - not just recent or keyword-matched.

Examples:
- Top influential: find_influential_memories(limit=10)
- By topic: find_influential_memories(query="system architecture", limit=10)
- By type: find_influential_memories(memory_type="breakthrough", limit=10)

Returns: Memories ranked by PageRank influence score.""",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional text to filter memories (keyword match)"},
                "memory_type": {
                    "type": "string",
                    "description": "Filter by memory type (breakthrough, milestone, technical, etc.)",
                },
                "min_pagerank": {
                    "type": ["number", "string"],
                    "description": "Minimum PageRank score threshold",
                    "default": 0.0001,
                },
                "limit": {"type": ["integer", "string"], "description": "Maximum results", "default": 15},
            },
        },
    ),
    types.Tool(
        name="find_community_memories",
        description="""Find memories in the same topic community using Leiden clustering.

Uses pre-computed community detection (Leiden algorithm) to find memories that belong
to the same topic cluster. Great for finding thematically related memories.

Examples:
- Same community as memory: find_community_memories(memory_id="memgraph_20260118_...")
- By community ID: find_community_memories(community_id=42)
- List communities: find_community_memories(list_communities=true)

Returns: Memories in the same community with their community metadata.""",
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {
                    "type": "string",
                    "description": "Find memories in same community as this memory",
                },
                "community_id": {
                    "type": ["integer", "string"],
                    "description": "Specific community ID to query",
                },
                "list_communities": {
                    "type": ["boolean", "string"],
                    "description": "If true, list all communities with counts instead of memories",
                    "default": False,
                },
                "limit": {
                    "type": ["integer", "string"],
                    "description": "Maximum memories per community",
                    "default": 20,
                },
            },
        },
    ),
    types.Tool(
        name="find_neural_pathways",
        description="""Find memories connected through specific neural pathway types.

Explores the specialized relationship types that encode different kinds of connections:
- TECHNICAL_SYNAPSE: Technical knowledge connections
- MILESTONE_PATHWAY: Achievement/milestone chains
- WISDOM_BRIDGE: Insight/wisdom connections
- SOLUTION_CHAIN: Problem→Solution relationships
- NARRATIVE_PATHWAY: Temporal narrative flow

Examples:
- Solution chains: find_neural_pathways(pathway_type="SOLUTION_CHAIN", limit=10)
- Wisdom connections: find_neural_pathways(pathway_type="WISDOM_BRIDGE", memory_id="...")
- All pathways from memory: find_neural_pathways(memory_id="...", pathway_type="all")

Returns: Memories connected through the specified neural pathway.""",
        inputSchema={
            "type": "object",
            "properties": {
                "pathway_type": {
                    "type": "string",
                    "enum": [
                        "TECHNICAL_SYNAPSE",
                        "MILESTONE_PATHWAY",
                        "WISDOM_BRIDGE",
                        "SOLUTION_CHAIN",
                        "NARRATIVE_PATHWAY",
                        "MCP_SYNAPSE",
                        "all",
                    ],
                    "description": "Type of neural pathway to explore",
                    "default": "all",
                },
                "memory_id": {"type": "string", "description": "Optional: start from specific memory"},
                "limit": {"type": ["integer", "string"], "description": "Maximum results", "default": 20},
            },
        },
    ),
    types.Tool(
        name="get_memory_graph_context",
        description="""Return one memory's full position in the knowledge graph in a single call.

Given a memory_id, this returns its immediate, all-facet neighborhood:
- Direct neighbors across every relationship type (each with its memory_id,
  memory_type, relationship type, direction, and edge weight/similarity),
- Community membership (the cluster id from graph enrichment),
- PageRank influence score for the node, and
- Any connected neural pathways.

Use when: you already hold a specific memory and want its surrounding context,
rather than running a keyword/vector search. For multi-hop paths beyond the
immediate neighborhood, use graph_traverse_memories; to find the memory itself
by query, use hybrid_search_memories.

memory_id format: "memgraph_<YYYYMMDD>_<HHMMSS>_<micros>", exactly as returned by
create_memory or get_recent_memories_temporal.

Returns (JSON text): {success, memory_id, neighbors:[...], community_id,
pagerank, pathways:[...]}. If the id is unknown, returns success=true with empty
collections (it does not error on a missing memory).""",
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {
                    "type": "string",
                    "description": (
                        "Target memory id (format memgraph_<YYYYMMDD>_<HHMMSS>_<micros>), "
                        "as returned by create_memory or get_recent_memories_temporal. "
                        "Required — no fuzzy matching; pass the exact id."
                    ),
                }
            },
            "required": ["memory_id"],
            "additionalProperties": False,
        },
    ),
]


# Handlers


async def _graph_traverse_memories(ctx: GraphContext, arguments: dict, start_time: float) -> types.CallToolResult:
    memory_id = ParamCoercer.to_string(arguments.get("memory_id"), "")
    depth = ParamCoercer.to_int(arguments.get("depth"), 2, min_val=1, max_val=5)
    relationship_types = ParamCoercer.to_list(
        arguments.get("relationship_types"),
        ["SEMANTIC_SIMILARITY", "NEURAL_SIMILAR", "TECHNICAL_SYNAPSE", "WISDOM_BRIDGE", "SOLUTION_CHAIN"],
    )
    min_similarity = ParamCoercer.to_number(arguments.get("min_similarity"), 0.5, min_val=0, max_val=1)
    limit = ParamCoercer.to_int(arguments.get("limit"), 20, min_val=1, max_val=100)

    # Build relationship type filter
    rel_types_str = "|".join(relationship_types)

    # Multi-hop traversal query
    query = f"""
    MATCH path = (start:Memory {{memory_id: $memory_id}})-[r:{rel_types_str}*1..{depth}]-(connected:Memory)
    WHERE ALL(rel IN relationships(path) WHERE
        COALESCE(rel.score, rel.similarity, rel.weight, 0.5) >= $min_similarity
    )
    WITH connected,
         length(path) as hops,
         [rel IN relationships(path) | type(rel)] as rel_types,
         [rel IN relationships(path) | COALESCE(rel.score, rel.similarity, rel.weight, 0.5)] as scores
    RETURN DISTINCT connected.memory_id as memory_id,
           connected.content as content,
           connected.memory_type as memory_type,
           connected.importance as importance,
           connected.pagerank_score as pagerank,
           hops,
           rel_types,
           scores,
           REDUCE(s = 1.0, score IN scores | s * score) as path_score
    ORDER BY path_score DESC, hops ASC
    LIMIT $limit
    """

    results = ctx.db.execute_query(query, memory_id=memory_id, min_similarity=min_similarity, limit=limit)

    duration_ms = (time.time() - start_time) * 1000
    result_data = {
        "success": True,
        "tool": "graph_traverse_memories",
        "start_memory": memory_id,
        "depth": depth,
        "relationship_types": relationship_types,
        "min_similarity": min_similarity,
        "results": [
            {
                "memory_id": r.get("memory_id"),
                "content_preview": (r.get("content") or "")[:200] + "..."
                if r.get("content") and len(r.get("content", "")) > 200
                else r.get("content"),
                "memory_type": r.get("memory_type"),
                "importance": r.get("importance"),
                "pagerank": r.get("pagerank"),
                "hops": r.get("hops"),
                "path_relationships": r.get("rel_types"),
                "path_scores": r.get("scores"),
                "combined_path_score": r.get("path_score"),
            }
            for r in results
        ],
        "count": len(results),
        "note": "Graph traversal through semantic/neural relationship network",
    }

    await ctx.publish_event("graph_traverse_memories", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _find_influential_memories(ctx: GraphContext, arguments: dict, start_time: float) -> types.CallToolResult:
    query_text = arguments.get("query")  # Can be None
    memory_type = arguments.get("memory_type")  # Can be None
    min_pagerank = ParamCoercer.to_number(arguments.get("min_pagerank"), 0.0001, min_val=0)
    limit = ParamCoercer.to_int(arguments.get("limit"), 15, min_val=1, max_val=100)

    # Build filters
    where_clauses = ["m.pagerank_score IS NOT NULL", "m.pagerank_score >= $min_pagerank"]
    if memory_type:
        where_clauses.append("m.memory_type = $memory_type")
    if query_text:
        where_clauses.append("m.content CONTAINS $query_text")

    where_str = " AND ".join(where_clauses)

    query = f"""
    MATCH (m:Memory)
    WHERE {where_str}
    RETURN m.memory_id as memory_id,
           m.content as content,
           m.memory_type as memory_type,
           m.importance as importance,
           m.pagerank_score as pagerank,
           m.salience_score as salience_score,
           m.leiden_community as community,
           m.timestamp as timestamp
    ORDER BY m.pagerank_score DESC
    LIMIT $limit
    """

    params = {"min_pagerank": min_pagerank, "limit": limit}
    if memory_type:
        params["memory_type"] = memory_type
    if query_text:
        params["query_text"] = query_text

    results = ctx.db.execute_query(query, **params)

    duration_ms = (time.time() - start_time) * 1000
    result_data = {
        "success": True,
        "tool": "find_influential_memories",
        "filters": {"query": query_text, "memory_type": memory_type, "min_pagerank": min_pagerank},
        "results": [
            {
                "memory_id": r.get("memory_id"),
                "content_preview": (r.get("content") or "")[:200] + "...",
                "memory_type": r.get("memory_type"),
                "importance": r.get("importance"),
                "pagerank": round(r.get("pagerank", 0), 6),
                "salience_score": r.get("salience_score"),
                "community": r.get("community"),
                "timestamp": r.get("timestamp"),
            }
            for r in results
        ],
        "count": len(results),
        "note": "PageRank-ranked influential memories (pagerank_score property)",
    }

    await ctx.publish_event("find_influential_memories", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _find_community_memories(ctx: GraphContext, arguments: dict, start_time: float) -> types.CallToolResult:
    memory_id = arguments.get("memory_id")  # Can be None
    community_id = arguments.get("community_id")  # Can be None (or int)
    if community_id is not None:
        community_id = ParamCoercer.to_int(community_id, 0)
    list_communities = ParamCoercer.to_bool(arguments.get("list_communities"), False)
    limit = ParamCoercer.to_int(arguments.get("limit"), 20, min_val=1, max_val=100)

    if list_communities:
        # List all communities with counts
        query = """
        MATCH (m:Memory)
        WHERE m.leiden_community IS NOT NULL
        WITH m.leiden_community as community, count(*) as member_count
        RETURN community, member_count
        ORDER BY member_count DESC
        LIMIT 50
        """
        results = ctx.db.execute_query(query)

        result_data = {
            "success": True,
            "tool": "find_community_memories",
            "mode": "list_communities",
            "communities": [
                {"community_id": r.get("community"), "member_count": r.get("member_count")} for r in results
            ],
            "total_communities": len(results),
        }
    else:
        # Find community for memory_id if not provided
        if memory_id and not community_id:
            comm_query = "MATCH (m:Memory {memory_id: $memory_id}) RETURN m.leiden_community as community"
            comm_result = ctx.db.execute_query(comm_query, memory_id=memory_id)
            if comm_result:
                community_id = comm_result[0].get("community")

        if community_id is None:
            result_data = {
                "success": False,
                "error": "No community found for memory or community_id not provided",
                "tool": "find_community_memories",
            }
        else:
            # Get memories in community
            query = """
            MATCH (m:Memory)
            WHERE m.leiden_community = $community_id
            RETURN m.memory_id as memory_id,
                   m.content as content,
                   m.memory_type as memory_type,
                   m.importance as importance,
                   m.pagerank_score as pagerank,
                   m.leiden_community as community
            ORDER BY COALESCE(m.pagerank_score, 0) DESC
            LIMIT $limit
            """
            results = ctx.db.execute_query(query, community_id=community_id, limit=limit)

            result_data = {
                "success": True,
                "tool": "find_community_memories",
                "community_id": community_id,
                "source_memory": memory_id,
                "results": [
                    {
                        "memory_id": r.get("memory_id"),
                        "content_preview": (r.get("content") or "")[:200] + "...",
                        "memory_type": r.get("memory_type"),
                        "importance": r.get("importance"),
                        "pagerank": r.get("pagerank"),
                    }
                    for r in results
                ],
                "count": len(results),
                "note": "Memories in same Leiden community (topic cluster)",
            }

    duration_ms = (time.time() - start_time) * 1000
    await ctx.publish_event("find_community_memories", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _find_neural_pathways(ctx: GraphContext, arguments: dict, start_time: float) -> types.CallToolResult:
    pathway_type = ParamCoercer.to_string(arguments.get("pathway_type"), "all")
    memory_id = arguments.get("memory_id")  # Can be None
    limit = ParamCoercer.to_int(arguments.get("limit"), 20, min_val=1, max_val=100)

    # Map pathway types
    all_pathways = [
        "TECHNICAL_SYNAPSE",
        "MILESTONE_PATHWAY",
        "WISDOM_BRIDGE",
        "SOLUTION_CHAIN",
        "NARRATIVE_PATHWAY",
        "MCP_SYNAPSE",
    ]

    rel_filter = "|".join(all_pathways) if pathway_type == "all" else pathway_type

    if memory_id:
        # Find pathways from specific memory
        query = f"""
        MATCH (start:Memory {{memory_id: $memory_id}})-[r:{rel_filter}]-(connected:Memory)
        RETURN connected.memory_id as memory_id,
               connected.content as content,
               connected.memory_type as memory_type,
               connected.importance as importance,
               type(r) as pathway_type,
               COALESCE(r.score, r.weight, r.strength, 0.5) as pathway_strength,
               startNode(r).memory_id = $memory_id as is_outgoing
        ORDER BY pathway_strength DESC
        LIMIT $limit
        """
        results = ctx.db.execute_query(query, memory_id=memory_id, limit=limit)
    else:
        # Find strongest pathways of type
        query = f"""
        MATCH (m1:Memory)-[r:{rel_filter}]->(m2:Memory)
        RETURN m1.memory_id as source_id,
               m2.memory_id as target_id,
               m1.content as source_content,
               m2.content as target_content,
               type(r) as pathway_type,
               COALESCE(r.score, r.weight, r.strength, 0.5) as pathway_strength
        ORDER BY pathway_strength DESC
        LIMIT $limit
        """
        results = ctx.db.execute_query(query, limit=limit)

    duration_ms = (time.time() - start_time) * 1000

    if memory_id:
        result_data = {
            "success": True,
            "tool": "find_neural_pathways",
            "source_memory": memory_id,
            "pathway_filter": pathway_type,
            "results": [
                {
                    "memory_id": r.get("memory_id"),
                    "content_preview": (r.get("content") or "")[:150] + "...",
                    "memory_type": r.get("memory_type"),
                    "pathway_type": r.get("pathway_type"),
                    "pathway_strength": r.get("pathway_strength"),
                    "direction": "outgoing" if r.get("is_outgoing") else "incoming",
                }
                for r in results
            ],
            "count": len(results),
        }
    else:
        result_data = {
            "success": True,
            "tool": "find_neural_pathways",
            "pathway_filter": pathway_type,
            "results": [
                {
                    "source_id": r.get("source_id"),
                    "target_id": r.get("target_id"),
                    "source_preview": (r.get("source_content") or "")[:100] + "...",
                    "target_preview": (r.get("target_content") or "")[:100] + "...",
                    "pathway_type": r.get("pathway_type"),
                    "pathway_strength": r.get("pathway_strength"),
                }
                for r in results
            ],
            "count": len(results),
            "note": f"Strongest {pathway_type} neural pathways in memory graph",
        }

    await ctx.publish_event("find_neural_pathways", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _get_memory_graph_context(ctx: GraphContext, arguments: dict, start_time: float) -> types.CallToolResult:
    memory_id = arguments.get("memory_id")

    # Get memory with all its graph properties
    memory_query = """
    MATCH (m:Memory {memory_id: $memory_id})
    RETURN m.memory_id as memory_id,
           m.content as content,
           m.memory_type as memory_type,
           m.importance as importance,
           m.pagerank_score as pagerank,
           m.salience_score as salience_score,
           m.leiden_community as community,
           m.neural_community as neural_community,
           m.degree_centrality as degree_centrality,
           m.timestamp as timestamp,
           labels(m) as labels
    """
    memory_result = ctx.db.execute_query(memory_query, memory_id=memory_id)

    if not memory_result:
        return types.CallToolResult(
            content=[
                {
                    "type": "text",
                    "text": json.dumps(
                        {"success": False, "error": f"Memory not found: {memory_id}"}, indent=2
                    ),
                }
            ],
            _meta=_RESULT_META,
        )

    memory_data = memory_result[0]

    # Get relationship summary
    rel_query = """
    MATCH (m:Memory {memory_id: $memory_id})-[r]-()
    RETURN type(r) as rel_type, count(*) as count
    ORDER BY count DESC
    """
    rel_summary = ctx.db.execute_query(rel_query, memory_id=memory_id)

    # Cross-domain links are not part of the open-source core; the key stays
    # in the result (always empty) so the return shape is stable.
    cross_domain: list[dict] = []

    # Get top similar memories
    similar_query = """
    MATCH (m:Memory {memory_id: $memory_id})-[r:SEMANTIC_SIMILARITY]-(other:Memory)
    RETURN other.memory_id as memory_id,
           other.content as content,
           other.memory_type as memory_type,
           COALESCE(r.score, r.similarity, 0.5) as similarity
    ORDER BY similarity DESC
    LIMIT 5
    """
    similar_memories = ctx.db.execute_query(similar_query, memory_id=memory_id)

    duration_ms = (time.time() - start_time) * 1000
    result_data = {
        "success": True,
        "tool": "get_memory_graph_context",
        "memory": {
            "memory_id": memory_data.get("memory_id"),
            "content_preview": (memory_data.get("content") or "")[:300] + "...",
            "memory_type": memory_data.get("memory_type"),
            "importance": memory_data.get("importance"),
            "labels": memory_data.get("labels"),
            "timestamp": memory_data.get("timestamp"),
        },
        "graph_metrics": {
            "pagerank": memory_data.get("pagerank"),
            "salience_score": memory_data.get("salience_score"),
            "degree_centrality": memory_data.get("degree_centrality"),
            "leiden_community": memory_data.get("community"),
            "neural_community": memory_data.get("neural_community"),
        },
        "relationship_summary": [{"type": r.get("rel_type"), "count": r.get("count")} for r in rel_summary],
        "cross_domain_links": [
            {
                "link_type": r.get("link_type"),
                "target_id": r.get("target_id"),
                "target_title": r.get("target_title"),
                "similarity": r.get("similarity"),
            }
            for r in cross_domain
        ],
        "top_similar_memories": [
            {
                "memory_id": r.get("memory_id"),
                "preview": (r.get("content") or "")[:100] + "...",
                "type": r.get("memory_type"),
                "similarity": r.get("similarity"),
            }
            for r in similar_memories
        ],
        "note": "Complete graph context for memory",
    }

    await ctx.publish_event("get_memory_graph_context", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


HANDLERS = {
    "graph_traverse_memories": _graph_traverse_memories,
    "find_influential_memories": _find_influential_memories,
    "find_community_memories": _find_community_memories,
    "find_neural_pathways": _find_neural_pathways,
    "get_memory_graph_context": _get_memory_graph_context,
}
