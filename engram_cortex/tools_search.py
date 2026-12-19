"""
Search tools for the engram-cortex MCP server:
get_recent_memories_temporal, hybrid_search_memories, get_memory_detail,
memory_search_magma, get_observations. Handlers receive their per-launch
dependencies via SearchContext.
"""

import json
import os
import sys
import time
from typing import Any

import mcp.types as types

from .search.enhanced_hybrid_search import SearchConfig
from .events import DomainType, EventType, MemoryEvent

from .db import ParamCoercer

# Max result size annotation for Claude Code v2.1.91+ (up to 500K allowed)
_RESULT_META = {"anthropic/maxResultSizeChars": 200000}


class SearchContext:
    """Per-launch dependencies for the search handlers (no closures).

    Bundles the objects the handlers used to read from the enclosing
    main() scope: the Memgraph wrapper, the enhanced hybrid search engine
    (or None), the MAGMA search callable + availability flag (loaded in
    the entry point), the Kafka producer (or None), whether Kafka is
    enabled, and the optional event publisher coroutine.
    """

    def __init__(self, db, enhanced_search, magma_search, magma_available, kafka_producer, enable_kafka, publish_event):
        self.db = db
        self.enhanced_search = enhanced_search
        self.magma_search = magma_search
        self.magma_available = magma_available
        self.kafka_producer = kafka_producer
        self.enable_kafka = enable_kafka
        self.publish_event = publish_event


# Tool schemas

TOOLS = [
    types.Tool(
        name="get_recent_memories_temporal",
        description="""Get recent memories in chronological order (newest first).

Examples:
- Get last 5 memories: get_recent_memories_temporal(limit=5)
- Get last 20 memories: get_recent_memories_temporal(limit=20)
- Skip noise: get_recent_memories_temporal(limit=10, exclude_types=["health_alert", "heartbeat"])
- Only breakthroughs: get_recent_memories_temporal(limit=5, memory_type="breakthrough")
- Summary scan: get_recent_memories_temporal(limit=20, detail_level="summary")
- Full detail: get_recent_memories_temporal(limit=5, detail_level="full")

Progressive disclosure: Use detail_level to control token usage.
- summary (~30 tokens/result): memory_id, type, importance, timestamp, first 50 chars. Default.
- context (~100 tokens/result): + 200-char preview, tags, source.
- full (~500 tokens/result): + complete content, all metadata.

Returns: List of memories with detail controlled by detail_level parameter""",
        inputSchema={
            "type": "object",
            "properties": {
                "limit": {
                    "type": ["integer", "string"],
                    "description": "Number of memories to retrieve",
                    "default": 10,
                },
                "exclude_types": {
                    "type": ["array", "string"],
                    "description": 'Memory types to exclude (e.g. ["health_alert", "heartbeat"] to skip telemetry noise). Accepts array or JSON string.',
                    "default": [],
                },
                "memory_type": {
                    "type": "string",
                    "description": "Filter to only this memory type (e.g. 'breakthrough', 'technical_insight')",
                },
                "detail_level": {
                    "type": "string",
                    "description": "Progressive disclosure: 'summary' (~30 tokens/result), 'context' (~100 tokens/result), 'full' (~500 tokens/result). Default: summary.",
                    "default": "summary",
                    "enum": ["summary", "context", "full"],
                },
            },
        },
    ),
    types.Tool(
        name="hybrid_search_memories",
        description="""Search memories using hybrid vector + BM25 keyword matching (MeshMind-inspired).

Examples:
- Semantic search: hybrid_search_memories(query="memory cortex architecture decisions", top_k=5)
- Keyword-heavy search: hybrid_search_memories(query="Memgraph migration", bm25_weight=0.7, vector_weight=0.3)
- Filter by type: hybrid_search_memories(query="breakthroughs", memory_type="breakthrough", top_k=10)
- Summary first: hybrid_search_memories(query="recent work", detail_level="summary")
- Full detail: hybrid_search_memories(query="specific memory", detail_level="full", top_k=3)

Progressive disclosure: Use detail_level to control token usage.
- summary (~30 tokens/result): memory_id, type, importance, timestamp, first 50 chars. Use for scanning.
- context (~100 tokens/result): + 200-char preview, tags, source. Use when deciding what to expand.
- full (~500 tokens/result): + complete content, all metadata. Use for deep dives.

Returns: List of memories with detail controlled by detail_level parameter""",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "top_k": {
                    "type": ["integer", "string"],
                    "description": "Number of results to return",
                    "default": 10,
                },
                "vector_weight": {
                    "type": ["number", "string"],
                    "description": "Weight for vector similarity (0-1)",
                    "default": 0.6,
                },
                "bm25_weight": {
                    "type": ["number", "string"],
                    "description": "Weight for BM25 keyword matching (0-1)",
                    "default": 0.4,
                },
                "min_importance": {
                    "type": ["number", "string"],
                    "description": "Minimum importance threshold (optional filter)",
                },
                "memory_type": {"type": "string", "description": "Filter by memory type (optional)"},
                "enable_cross_encoder": {
                    "type": ["boolean", "string"],
                    "description": "Enable cross-encoder re-ranking for better precision (default: true)",
                    "default": True,
                },
                "enable_llm_rerank": {
                    "type": ["boolean", "string"],
                    "description": "Enable LLM re-ranking via LLM_URL for highest precision (slower)",
                    "default": False,
                },
                "detail_level": {
                    "type": "string",
                    "description": "Progressive disclosure level: 'summary' (~30 tokens/result), 'context' (~100 tokens/result), 'full' (~500 tokens/result). Default: summary.",
                    "default": "summary",
                    "enum": ["summary", "context", "full"],
                },
            },
            "required": ["query"],
        },
    ),
    types.Tool(
        name="get_memory_detail",
        description="""Retrieve full content of a specific memory by ID.

Use after hybrid_search_memories when you need the complete content
of a specific result. Search returns previews; this returns full text.

Two-stage retrieval pattern: search first (token-efficient previews),
then get_memory_detail for specific memories you need in full.""",
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "The memory node ID from search results"},
                "max_length": {
                    "type": ["integer", "string"],
                    "description": "Maximum content length to return",
                    "default": 5000,
                },
            },
            "required": ["memory_id"],
        },
    ),
    types.Tool(
        name="memory_search_magma",
        description="""MAGMA-powered memory search using intent-aware multi-graph traversal.

Based on the MAGMA paper (arXiv:2601.03236), this search:
1. Classifies query intent: WHY (causal), WHEN (temporal), ENTITY (about X), GENERAL
2. Finds anchor memories via vector + keyword + recency fusion (Reciprocal Rank Fusion)
3. Expands through SEMANTIC_SIMILARITY, NEXT, CAUSED, and MENTIONS edges with intent-weighted scoring
4. Synthesizes results in intent-appropriate order (chronological, causal, entity-grouped, or by score)

Use this for complex queries where basic keyword search falls short. Especially good for:
- "Why did X happen?" — follows CAUSED edges to find causal chains
- "What happened after X?" — follows NEXT/temporal edges
- "Everything about X" — follows MENTIONS/entity edges
- General questions — balanced multi-graph traversal

Examples:
- memory_search_magma(query="why did we switch to Memgraph")
- memory_search_magma(query="what happened after the v3 training run", intent_hint="WHEN")
- memory_search_magma(query="everything about the cortex architecture", intent_hint="ENTITY")
- memory_search_magma(query="recent breakthroughs", max_results=5)
- Summary scan: memory_search_magma(query="recent work", detail_level="summary")

Progressive disclosure: Use detail_level to control token usage.
- summary (~30 tokens/result): first 50 chars, type, score. Default.
- context (~100 tokens/result): 200-char preview, tags.
- full (~500 tokens/result): complete content, all metadata.

Returns: Intent classification, anchor count, traversal count, and ordered results.""",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language search query"},
                "intent_hint": {
                    "type": "string",
                    "description": "Override auto-classification: WHY, WHEN, ENTITY, or GENERAL",
                    "enum": ["WHY", "WHEN", "ENTITY", "GENERAL"],
                },
                "max_results": {
                    "type": ["integer", "string"],
                    "description": "Maximum results to return",
                    "default": 10,
                },
                "max_depth": {
                    "type": ["integer", "string"],
                    "description": "Maximum graph traversal depth (1-3)",
                    "default": 2,
                },
                "return_paths": {
                    "type": ["boolean", "string"],
                    "description": "Include traversal depth in results",
                    "default": False,
                },
                "detail_level": {
                    "type": "string",
                    "description": "Progressive disclosure: 'summary' (~30 tokens/result), 'context' (~100 tokens/result), 'full' (~500 tokens/result). Default: summary.",
                    "default": "summary",
                    "enum": ["summary", "context", "full"],
                },
            },
            "required": ["query"],
        },
    ),
    # ===== OBSERVATION RETRIEVAL =====
    types.Tool(
        name="get_observations",
        description="""Get auto-captured observations from recent sessions.

Observations are auto-captured engrams (memory_type='observation',
source='auto_observation') written by an ingestion hook when significant
tool calls occur. Use this to review recent activity without reading full
session transcripts.

Examples:
- get_observations(limit=10) — last 10 observations
- get_observations(observation_type="feature") — only feature observations
- get_observations(limit=20, observation_type="decision") — recent decisions

Returns: List of observations with type, tool, file, and compressed summary.""",
        inputSchema={
            "type": "object",
            "properties": {
                "limit": {
                    "type": ["integer", "string"],
                    "description": "Number of observations to return (default 10)",
                    "default": 10,
                },
                "observation_type": {
                    "type": "string",
                    "description": "Filter by type: decision, bugfix, feature, refactor, discovery, change",
                },
            },
        },
    ),
]


# Handlers


async def _get_recent_memories_temporal(ctx: SearchContext, arguments: dict, start_time: float) -> types.CallToolResult:
    limit = ParamCoercer.to_int(arguments.get("limit") if arguments else None, 10, min_val=1, max_val=100)
    exclude_types = ParamCoercer.to_list(arguments.get("exclude_types") if arguments else None, [])
    memory_type_filter = ParamCoercer.to_string(arguments.get("memory_type") if arguments else None, "")
    temporal_detail_level = ParamCoercer.to_string(arguments.get("detail_level") if arguments else None, "summary")
    if temporal_detail_level not in ("summary", "context", "full"):
        temporal_detail_level = "summary"

    # Build dynamic WHERE clause
    where_parts = ["m.timestamp IS NOT NULL"]
    query_params = {"limit": limit}

    if exclude_types:
        where_parts.append("NOT m.memory_type IN $exclude_types")
        query_params["exclude_types"] = exclude_types

    if memory_type_filter:
        where_parts.append("m.memory_type = $memory_type_filter")
        query_params["memory_type_filter"] = memory_type_filter

    where_clause = " AND ".join(where_parts)

    query = f"""
    MATCH (m:Memory)
    WHERE {where_clause}
    WITH m,
         CASE
           WHEN m.timestamp IS NOT NULL THEN toString(m.timestamp)
           ELSE '1970-01-01'
         END as sort_timestamp
    ORDER BY sort_timestamp DESC
    LIMIT $limit
    RETURN {{
        memory_id: m.memory_id,
        content: m.content,
        memory_type: m.memory_type,
        importance: m.importance,
        timestamp: m.timestamp,
        created_at: m.created_at,
        context_tags: m.context_tags,
        source: m.source,
        title: m.title,
        severity: m.severity,
        status: m.status,
        perspective: m.perspective,
        foresight: m.foresight,
        labels: labels(m)
    }} as m
    """

    results = ctx.db.execute_query(query, **query_params)

    # Publish to Kafka if enabled
    if ctx.enable_kafka and ctx.kafka_producer:
        try:
            event = MemoryEvent(
                event_type=EventType.MEMORY_RETRIEVED,
                domain=DomainType.MEMORY,
                memory_id="batch_retrieval",
                content=f"Retrieved {len(results)} recent memories",
                memory_type="retrieval",
                importance=0.3,
            )
            await ctx.kafka_producer.publish_memory_event(event)
        except Exception as e:
            print(f"Kafka publish failed: {e}", file=sys.stderr)

    # Apply progressive disclosure
    disclosed_results = []
    for r in results:
        m = r.get("m", r) if isinstance(r, dict) else r
        if not isinstance(m, dict):
            disclosed_results.append(r)
            continue
        content = m.get("content") or ""

        if temporal_detail_level == "summary":
            disclosed_results.append({
                "m": {
                    "memory_id": m.get("memory_id"),
                    "title": content[:50],
                    "memory_type": m.get("memory_type"),
                    "importance": m.get("importance"),
                    "timestamp": m.get("timestamp") or m.get("created_at"),
                }
            })
        elif temporal_detail_level == "context":
            entry = {
                "m": {
                    "memory_id": m.get("memory_id"),
                    "content_preview": content[:200],
                    "memory_type": m.get("memory_type"),
                    "importance": m.get("importance"),
                    "timestamp": m.get("timestamp") or m.get("created_at"),
                    "context_tags": m.get("context_tags"),
                    "source": m.get("source"),
                }
            }
            # Include perspective at context level when present
            if m.get("perspective"):
                entry["m"]["perspective"] = m.get("perspective")
            disclosed_results.append(entry)
        else:  # full — current behavior
            disclosed_results.append(r)

    return types.CallToolResult(
        content=[
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "success": True,
                        "tool": "get_recent_memories_temporal",
                        "results": disclosed_results,
                        "count": len(disclosed_results),
                        "detail_level": temporal_detail_level,
                        "kafka_enabled": ctx.enable_kafka,
                        "note": f"Progressive disclosure: {temporal_detail_level} level. Use detail_level='context' or 'full' for more detail.",
                    },
                    indent=2,
                    default=str,
                ),
            }
        ],
        _meta=_RESULT_META,
    )


async def _hybrid_search_memories(ctx: SearchContext, arguments: dict, start_time: float) -> types.CallToolResult:
    if not ctx.enhanced_search:
        return types.CallToolResult(
            content=[
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "success": False,
                            "error": "Enhanced hybrid search engine not initialized",
                            "note": "Check server logs for initialization errors",
                        },
                        indent=2,
                    ),
                }
            ],
            _meta=_RESULT_META,
        )

    query = ParamCoercer.to_string(arguments.get("query"), "")
    top_k = ParamCoercer.to_int(arguments.get("top_k"), 10, min_val=1, max_val=100)
    vector_weight = ParamCoercer.to_number(arguments.get("vector_weight"), 0.6, min_val=0, max_val=1)
    bm25_weight = ParamCoercer.to_number(arguments.get("bm25_weight"), 0.4, min_val=0, max_val=1)
    enable_cross_encoder = ParamCoercer.to_bool(arguments.get("enable_cross_encoder"), True)
    enable_llm_rerank = ParamCoercer.to_bool(arguments.get("enable_llm_rerank"), False)
    detail_level = ParamCoercer.to_string(arguments.get("detail_level"), "summary")
    if detail_level not in ("summary", "context", "full"):
        detail_level = "summary"

    # Build filters
    filters = {}
    if "min_importance" in arguments:
        filters["importance_threshold"] = ParamCoercer.to_number(arguments["min_importance"], 0.0)
    if "memory_type" in arguments:
        filters["memory_type"] = arguments["memory_type"]

    # Create config override for this query
    config_override = SearchConfig(
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        enable_cross_encoder=enable_cross_encoder,
        enable_llm_rerank=enable_llm_rerank,
        enable_importance_boost=True,
        enable_recency_boost=True,
    )

    # Perform enhanced hybrid search
    results = ctx.enhanced_search.search(
        query=query,
        domain="memory",
        top_k=top_k,
        config_override=config_override,
        filters=filters if filters else None,
    )

    # Format results with progressive disclosure
    search_results = []
    for result in results:
        doc = result.document_data or {}

        # Layer 1: Summary (~30 tokens/result) — always included
        entry = {
            "memory_id": result.document_id,
            "title": (doc.get("content") or "")[:50],
            "memory_type": doc.get("memory_type"),
            "importance": doc.get("importance"),
            "timestamp": doc.get("timestamp") or doc.get("created_at"),
            "final_score": round(result.final_score, 4),
        }

        # Cortex association provenance — surface walked-synapse results so the
        # caller can see WHICH memory was reached via WHICH causal edge from WHICH seed.
        if getattr(result, "is_association", False):
            entry["is_association"] = True
            entry["source_edge"] = result.source_edge
            entry["association_seed"] = result.association_seed
            entry["association_hops"] = result.association_hops
        elif getattr(result, "is_lexical_entry", False):
            entry["is_lexical_entry"] = True

        # Layer 2: Context (~100 tokens/result) — adds preview + tags
        if detail_level in ("context", "full"):
            entry["content_preview"] = (doc.get("content") or "")[:200]
            entry["context_tags"] = doc.get("context_tags")
            entry["source"] = doc.get("source")
            entry["hybrid_score"] = round(result.hybrid_score, 4)
            entry["connection_count"] = result.connection_count
            if doc.get("perspective"):
                entry["perspective"] = doc.get("perspective")

        # Layer 3: Full (~500 tokens/result) — complete content + all scores
        if detail_level == "full":
            entry["content"] = doc.get("content")
            entry["foresight"] = doc.get("foresight")
            entry["perspective"] = doc.get("perspective")
            entry["vector_score"] = round(result.vector_score, 4)
            entry["bm25_score"] = round(result.bm25_score, 4)
            entry["importance_boost"] = round(result.importance_boost, 4)
            entry["recency_boost"] = round(result.recency_boost, 4)
            entry["graph_boost"] = round(result.graph_boost, 4)
            entry["cross_encoder_score"] = (
                round(result.cross_encoder_score, 4)
                if result.cross_encoder_score
                else None
            )
            entry["llm_score"] = round(result.llm_score, 4) if result.llm_score else None

        search_results.append(entry)

    # Publish to Kafka if enabled
    if ctx.enable_kafka and ctx.kafka_producer:
        try:
            event = MemoryEvent(
                event_type=EventType.MEMORY_RETRIEVED,
                domain=DomainType.MEMORY,
                memory_id="enhanced_hybrid_search",
                content=f"Enhanced hybrid search: {query}",
                memory_type="search",
                importance=0.3,
            )
            await ctx.kafka_producer.publish_memory_event(event)
        except Exception as e:
            print(f"Kafka publish failed: {e}", file=sys.stderr)

    duration_ms = (time.time() - start_time) * 1000
    result_data = {
        "success": True,
        "tool": "hybrid_search_memories",
        "query": query,
        "results": search_results,
        "count": len(search_results),
        "features": {
            "vector_weight": vector_weight,
            "bm25_weight": bm25_weight,
            "cross_encoder": enable_cross_encoder,
            "llm_rerank": enable_llm_rerank,
            "importance_boost": True,
            "recency_boost": True,
            "graph_boost": True,  # Graph-aware centrality boost
        },
        "filters": filters if filters else {},
        "kafka_enabled": ctx.enable_kafka,
        "detail_level": detail_level,
        "note": f"Progressive disclosure: {detail_level} level. Use detail_level='context' or 'full' for more detail.",
    }

    # Publish lifecycle event (no-op unless a publisher is wired)
    await ctx.publish_event("hybrid_search_memories", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _get_memory_detail(ctx: SearchContext, arguments: dict, start_time: float) -> types.CallToolResult:
    memory_id = ParamCoercer.to_string(arguments.get("memory_id"), "")
    max_length = ParamCoercer.to_int(arguments.get("max_length"), 5000, min_val=100, max_val=50000)

    if not memory_id:
        return types.CallToolResult(
            content=[
                {"type": "text", "text": json.dumps({"success": False, "error": "memory_id is required"})}
            ],
            _meta=_RESULT_META,
        )

    query = """
    MATCH (m:Memory {memory_id: $memory_id})
    RETURN m.memory_id AS id,
           m.content AS content,
           m.memory_type AS memory_type,
           m.importance AS importance,
           m.context_tags AS context_tags,
           m.created_at AS created_at,
           m.timestamp AS timestamp
    """
    records = ctx.db.execute_query(query, memory_id=memory_id)

    if not records:
        return types.CallToolResult(
            content=[
                {
                    "type": "text",
                    "text": json.dumps({"success": False, "error": f"Memory {memory_id} not found"}),
                }
            ],
            _meta=_RESULT_META,
        )

    record = records[0]
    content = record.get("content", "") or ""
    truncated = False
    if len(content) > max_length:
        content = content[:max_length] + f"\n...[truncated at {max_length} chars]"
        truncated = True

    result_data = {
        "success": True,
        "tool": "get_memory_detail",
        "memory": {
            "id": record.get("id"),
            "content": content,
            "memory_type": record.get("memory_type"),
            "importance": record.get("importance"),
            "context_tags": record.get("context_tags"),
            "created_at": record.get("created_at") or "",
            "timestamp": record.get("timestamp") or "",
            "truncated": truncated,
        },
        "note": "Full memory content (use after hybrid_search_memories for two-stage retrieval)",
    }

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _memory_search_magma(ctx: SearchContext, arguments: dict, start_time: float) -> types.CallToolResult:
    if not ctx.magma_available or ctx.magma_search is None:
        return types.CallToolResult(
            content=[
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "success": False,
                            "error": "MAGMA module not available (engram_cortex.magma requires httpx).",
                            "tool": "memory_search_magma",
                        },
                        indent=2,
                    ),
                }
            ],
            _meta=_RESULT_META,
        )

    query_text = ParamCoercer.to_string(arguments.get("query"), "")
    intent_hint = ParamCoercer.to_string(arguments.get("intent_hint"), "")
    max_results = ParamCoercer.to_int(arguments.get("max_results"), 10, min_val=1, max_val=50)
    max_depth = ParamCoercer.to_int(arguments.get("max_depth"), 2, min_val=1, max_val=3)
    return_paths = ParamCoercer.to_bool(arguments.get("return_paths"), False)
    magma_detail_level = ParamCoercer.to_string(arguments.get("detail_level"), "summary")
    if magma_detail_level not in ("summary", "context", "full"):
        magma_detail_level = "summary"

    if not query_text:
        return types.CallToolResult(
            content=[
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "success": False,
                            "error": "query parameter is required",
                            "tool": "memory_search_magma",
                        },
                        indent=2,
                    ),
                }
            ],
            _meta=_RESULT_META,
        )

    # Run MAGMA search against the engram schema (Memory/memory_id/timestamp)
    magma_result = await ctx.magma_search(
        driver=ctx.db.driver,
        query=query_text,
        max_results=max_results,
        max_depth=max_depth,
        intent_hint=intent_hint or None,
        return_paths=return_paths,
        memory_label="Memory",
        id_field="memory_id",
        timestamp_field="timestamp",
        llama_url=os.getenv("EMBEDDINGS_URL", "http://localhost:8082"),
        embedding_model="qwen3-embedding",
    )

    result_data = magma_result.to_dict()
    result_data["success"] = True
    result_data["tool"] = "memory_search_magma"

    # Apply progressive disclosure to MAGMA results
    result_data["detail_level"] = magma_detail_level
    for r in result_data.get("results", []):
        content = r.get("content", "")
        if magma_detail_level == "summary":
            # ~30 tokens: title + type + score only
            r["content"] = content[:50] + ("..." if len(content) > 50 else "")
            # Remove verbose fields
            for key in ["context_tags", "foresight", "source"]:
                r.pop(key, None)
        elif magma_detail_level == "context":
            # ~100 tokens: 200-char preview + tags
            r["content"] = content[:200] + ("..." if len(content) > 200 else "")
        # else full: keep complete content

    # Publish to Kafka if enabled
    if ctx.enable_kafka and ctx.kafka_producer:
        try:
            event = MemoryEvent(
                event_type=EventType.MEMORY_RETRIEVED,
                domain=DomainType.MEMORY,
                memory_id="magma_search",
                content=f"MAGMA search ({result_data.get('intent', '?')}): {query_text}",
                memory_type="magma_search",
                importance=0.4,
            )
            await ctx.kafka_producer.publish_memory_event(event)
        except Exception as e:
            print(f"Kafka publish failed: {e}", file=sys.stderr)

    duration_ms = (time.time() - start_time) * 1000
    await ctx.publish_event("memory_search_magma", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _get_observations(ctx: SearchContext, arguments: dict, start_time: float) -> types.CallToolResult:
    obs_limit = ParamCoercer.to_int(arguments.get("limit") if arguments else None, 10, min_val=1, max_val=50)
    obs_type_filter = ParamCoercer.to_string(arguments.get("observation_type") if arguments else None, "")

    where_parts = ["m.memory_type = 'observation'", "m.source = 'auto_observation'"]
    query_params = {"limit": obs_limit}

    if obs_type_filter:
        where_parts.append("m.observation_type = $obs_type")
        query_params["obs_type"] = obs_type_filter

    where_clause = " AND ".join(where_parts)

    obs_query = f"""
    MATCH (m:Observation)
    WHERE {where_clause}
    RETURN {{
        memory_id: m.memory_id,
        content: m.content,
        observation_type: m.observation_type,
        tool_name: m.tool_name,
        file_path: m.file_path,
        timestamp: m.timestamp,
        importance: m.importance
    }} as obs
    ORDER BY m.timestamp DESC
    LIMIT $limit
    """

    obs_results = ctx.db.execute_query(obs_query, **query_params)

    return types.CallToolResult(
        content=[
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "success": True,
                        "tool": "get_observations",
                        "results": obs_results,
                        "count": len(obs_results),
                        "note": "Auto-captured observations (memory_type=observation)",
                    },
                    indent=2,
                    default=str,
                ),
            }
        ],
        _meta=_RESULT_META,
    )


HANDLERS = {
    "get_recent_memories_temporal": _get_recent_memories_temporal,
    "hybrid_search_memories": _hybrid_search_memories,
    "get_memory_detail": _get_memory_detail,
    "memory_search_magma": _memory_search_magma,
    "get_observations": _get_observations,
}
