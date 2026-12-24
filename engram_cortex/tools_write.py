"""
Write tools for the engram-cortex MCP server: create_memory,
update_memory, auto_create_predicted_links. Handlers receive their
per-launch dependencies (db, optional Kafka producer, event publisher)
via WriteContext.
"""

import json
import os
import re
import sys
import time
from datetime import datetime

import mcp.types as types

from .autolink import auto_link_memory
from .db import MEMORY_TYPE_LABELS, ParamCoercer

# Max result size annotation for Claude Code v2.1.91+ (up to 500K allowed)
_RESULT_META = {"anthropic/maxResultSizeChars": 200000}


class WriteContext:
    """Per-launch dependencies for the write handlers (no closures).

    Bundles the objects the handlers used to read from the enclosing
    main() scope: the Memgraph wrapper, the Kafka producer (or None),
    whether Kafka is enabled, and the optional event publisher coroutine.
    """

    def __init__(self, db, kafka_producer, enable_kafka, publish_event):
        self.db = db
        self.kafka_producer = kafka_producer
        self.enable_kafka = enable_kafka
        self.publish_event = publish_event


# Embedding helper (shared by create_memory and update_memory).
# llama.cpp servers accept at most --ubatch-size tokens per sequence, so we
# truncate to a token-safe char budget and use a generous timeout.

EMBED_CHAR_BUDGET = 4000
EMBED_TIMEOUT_S = 90
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding")


def _request_embedding(text: str):
    if not text:
        return None
    url = os.getenv("EMBEDDINGS_URL", "http://localhost:8082")
    api_key = os.getenv("EMBEDDINGS_API_KEY", "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        import requests

        response = requests.post(
            f"{url}/v1/embeddings",
            headers=headers,
            json={"model": EMBEDDING_MODEL, "input": text[:EMBED_CHAR_BUDGET]},
            timeout=EMBED_TIMEOUT_S,
        )
        if response.status_code == 200:
            items = response.json().get("data", [])
            if items:
                return items[0].get("embedding")
        print(f"⚠️ Embedding failed: HTTP {response.status_code}", file=sys.stderr)
    except Exception as e:
        print(f"⚠️ Embedding generation failed: {e}", file=sys.stderr)
    return None


# Tool schemas

TOOLS = [
    types.Tool(
        name="create_memory",
        description="""Create a new engram (memory) with automatic embedding generation.

Examples:
- Technical insight: create_memory(content="Discovered ReAct pattern improves agent reasoning", memory_type="technical_insight", importance=0.8, context_tags=["ReAct", "agents", "prompting"])
- Breakthrough: create_memory(content="Fine-tune v3 reached 0.28 eval loss", memory_type="breakthrough", importance=0.95, context_tags=["training", "milestone"])
- With foresight: create_memory(content="The staging API listens on port 8443, not 443", memory_type="operational_lesson", importance=0.9, foresight="Relevant when: configuring service URLs, debugging connection failures", context_tags=["networking", "staging"])
- Knowledge gap: create_memory(content="Missing knowledge: graph attention mechanisms", memory_type="knowledge_gap", importance=0.7, context_tags=["knowledge_graphs", "gap"])
- With perspective: create_memory(content="The debate surfaced three design flaws early", memory_type="insight", importance=0.85, perspective="Letting the debate play out rather than synthesizing early was the right call — the flaws would have shipped otherwise.", context_tags=["team-dynamics", "debate"])
- General note: create_memory(content="User prefers concise responses", memory_type="general", importance=0.5)

Memory types: general, technical, technical_solution, breakthrough, milestone, insight, solution, knowledge_gap, reflection, operational_lesson, observation
Foresight: tag memories with predicted future relevance. Write as "Relevant when: <scenarios>".
Perspective: the agent's subjective lens on the memory — why it matters, what was learned, how it connects to the bigger picture. Not metadata — your point of view.
Returns: memory_id, success status, embedding confirmation""",
        inputSchema={
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Memory content"},
                "memory_type": {"type": "string", "description": "Type of memory", "default": "general"},
                "importance": {
                    "type": ["number", "string"],
                    "description": "Importance score (0-1). Accepts number or string (coerced).",
                    "default": 0.5,
                },
                "foresight": {
                    "type": "string",
                    "description": "Predicted future relevance. Describe when this memory will be useful. Format: 'Relevant when: <scenario1>, <scenario2>'. Memories with foresight get boosted in MAGMA retrieval when context matches.",
                    "default": "",
                },
                "perspective": {
                    "type": "string",
                    "description": "The agent's subjective perspective on this memory — why it matters, what was learned, how it connects to the bigger picture. This is your point of view, not just facts. Write naturally: what do you think about this?",
                    "default": "",
                },
                "context_tags": {
                    "type": ["array", "string"],
                    "description": "Context tags for the memory. Accepts array or JSON string (coerced).",
                    "default": [],
                },
                "epistemic_tier": {
                    "type": "string",
                    "enum": ["T1", "T2", "T3", "T4", "T5"],
                    "description": "Evidence strength: T1 replicated measurement, T2 single controlled A/B, T3 unablated production adoption, T4 practitioner lore, T5 untested hypothesis. Optional.",
                },
            },
            "required": ["content"],
        },
    ),
    types.Tool(
        name="update_memory",
        description="""Update an existing memory's content, importance, type, tags, or foresight.

Use this to correct outdated memories, adjust importance scores, add/update foresight tags,
or fix incorrect information. The memory retains its ID, relationships, and graph position.
Only specified fields are updated — omitted fields remain unchanged.

Optionally regenerates the embedding if content changes (default: True when content changes).

Examples:
- Fix content: update_memory(memory_id="memgraph_20260312_...", content="Corrected information here")
- Adjust importance: update_memory(memory_id="memgraph_20260312_...", importance=0.9)
- Add foresight: update_memory(memory_id="memgraph_20260312_...", foresight="Relevant when: deploying new agents")
- Update tags: update_memory(memory_id="memgraph_20260312_...", context_tags=["new-tag", "updated"])
- Change type: update_memory(memory_id="memgraph_20260312_...", memory_type="milestone")
- Archive: update_memory(memory_id="memgraph_20260312_...", status="archived")
- Multiple fields: update_memory(memory_id="memgraph_20260312_...", content="Updated content", importance=0.8, context_tags=["corrected"])

Returns: Updated memory fields, embedding regeneration status, Kafka event confirmation.""",
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "The memory_id of the memory to update"},
                "content": {
                    "type": "string",
                    "description": "New content (replaces existing). Triggers embedding regeneration.",
                },
                "memory_type": {
                    "type": "string",
                    "description": "New memory type (general, technical, breakthrough, milestone, etc.)",
                },
                "importance": {"type": ["number", "string"], "description": "New importance score (0-1)"},
                "foresight": {
                    "type": "string",
                    "description": "New foresight tag. Format: 'Relevant when: <scenarios>'",
                },
                "perspective": {
                    "type": "string",
                    "description": "New perspective — the agent's subjective lens on the memory.",
                },
                "context_tags": {
                    "type": ["array", "string"],
                    "description": "New context tags (replaces existing). Accepts array or JSON string.",
                },
                "status": {
                    "type": "string",
                    "description": "Set status: 'active', 'archived', 'consolidated'",
                    "enum": ["active", "archived", "consolidated"],
                },
                "epistemic_tier": {
                    "type": "string",
                    "enum": ["T1", "T2", "T3", "T4", "T5"],
                    "description": "Update evidence strength (e.g. promote a T5 hypothesis to T2 once measured).",
                },
                "regenerate_embedding": {
                    "type": ["boolean", "string"],
                    "description": "Force embedding regeneration even if content unchanged. Default: True when content changes.",
                    "default": False,
                },
            },
            "required": ["memory_id"],
        },
    ),
    types.Tool(
        name="auto_create_predicted_links",
        description="""Automatically create high-confidence predicted links in the Memory Domain.

Uses graph structure analysis to find memories that SHOULD be connected but aren't,
then creates PREDICTED_LINK relationships for high-confidence predictions.

This helps the knowledge graph self-organize by surfacing hidden connections.

Examples:
- Auto-link from a memory: auto_create_predicted_links(source_memory_id="memgraph_20260118_...")
- With custom threshold: auto_create_predicted_links(source_memory_id="...", min_confidence=0.85)
- Dry run: auto_create_predicted_links(source_memory_id="...", dry_run=true)

Returns: List of created (or predicted) links with confidence scores.""",
        inputSchema={
            "type": "object",
            "properties": {
                "source_memory_id": {"type": "string", "description": "Source memory ID to find links from"},
                "min_confidence": {
                    "type": ["number", "string"],
                    "description": "Minimum confidence threshold for link creation (0-1)",
                    "default": 0.8,
                },
                "max_links": {
                    "type": ["integer", "string"],
                    "description": "Maximum number of links to create",
                    "default": 5,
                },
                "dry_run": {
                    "type": ["boolean", "string"],
                    "description": "If true, only predict without creating links",
                    "default": False,
                },
            },
            "required": ["source_memory_id"],
        },
    ),
]


# Handlers

async def _create_memory(ctx: WriteContext, arguments: dict, start_time: float) -> types.CallToolResult:
    content = ParamCoercer.to_string(arguments.get("content"), "")
    memory_type = ParamCoercer.to_string(arguments.get("memory_type"), "general")
    importance = ParamCoercer.to_number(arguments.get("importance"), 0.5, min_val=0, max_val=1)
    foresight = ParamCoercer.to_string(arguments.get("foresight"), "")
    perspective = ParamCoercer.to_string(arguments.get("perspective"), "")
    context_tags = ParamCoercer.to_list(arguments.get("context_tags"), [])
    epistemic_tier = ParamCoercer.to_string(arguments.get("epistemic_tier"), "").upper().strip()
    if epistemic_tier not in ("T1", "T2", "T3", "T4", "T5"):
        epistemic_tier = None
    # Extra node properties set at create time (e.g. session_id, seq, part,
    # speaker for verbatim conversation capture). Not part of the MCP tool
    # inputSchema; in-process callers pass them in the arguments dict. Keys
    # are sanitized to valid Cypher parameter names.
    extra_properties = ParamCoercer.to_dict(arguments.get("extra_properties"), {})
    extra_params = {re.sub(r"\W", "_", k): v for k, v in extra_properties.items()}
    extra_clauses = (
        ",\n            " + ",\n            ".join(f"{k}: ${k}" for k in extra_params)
        if extra_params
        else ""
    )

    # Generate memory ID
    timestamp = datetime.now()
    memory_id = f"memgraph_{timestamp.strftime('%Y%m%d_%H%M%S')}_{hash(content) % 1000000:06d}"
    # Writer identity (m.source). Set per server launch via
    # ENGRAM_MEMORY_SOURCE; unset leaves source null.
    source = os.getenv("ENGRAM_MEMORY_SOURCE", "").strip() or None

    # Get labels for memory type
    labels = MEMORY_TYPE_LABELS.get(memory_type, ["Memory", "Engram"])
    labels_str = ":".join(labels)

    # Generate embedding for semantic search via llama-server
    embedding = _request_embedding(content)

    preview = content[:100] + "..." if len(content) > 100 else content

    # Estimate token cost (chars * 1.3 ≈ tokens for English text)
    token_cost = int(len(content) * 1.3)

    # Create memory in Memgraph with embedding
    # Store as both neural_embedding (search-engine field) and embedding (vector index)
    if embedding:
        query = f"""
        CREATE (m:{labels_str} {{
            memory_id: $memory_id,
            content: $content,
            memory_type: $memory_type,
            importance: $importance,
            foresight: $foresight,
            perspective: $perspective,
            source: $source,
            q_value: $importance,
            access_count: 0,
            epistemic_tier: $epistemic_tier,
            last_accessed: $timestamp,
            created_at: $timestamp,
            context_tags: $context_tags,
            timestamp: $timestamp,
            content_preview: $preview,
            embedding: $embedding,
            neural_embedding: $embedding,
            neural_embedding_model: $embedding_model,
            neural_embedding_dimensions: $embedding_dim,
            neural_embedding_generated: datetime(),
            token_cost: $token_cost{extra_clauses}
        }})
        RETURN {{
            memory_id: m.memory_id,
            content: m.content,
            memory_type: m.memory_type,
            importance: m.importance,
            foresight: m.foresight,
            perspective: m.perspective,
            q_value: m.q_value,
            timestamp: m.timestamp,
            context_tags: m.context_tags,
            labels: labels(m)
        }} as m
        """
        results = ctx.db.execute_query(
            query,
            memory_id=memory_id,
            epistemic_tier=epistemic_tier,
            content=content,
            memory_type=memory_type,
            importance=importance,
            foresight=foresight,
            perspective=perspective,
            source=source,
            context_tags=context_tags,
            timestamp=timestamp.isoformat(),
            preview=preview,
            embedding=embedding,
            embedding_model=EMBEDDING_MODEL,
            embedding_dim=len(embedding),
            token_cost=token_cost,
            **extra_params,
        )
    else:
        # Fallback without embedding
        query = f"""
        CREATE (m:{labels_str} {{
            memory_id: $memory_id,
            content: $content,
            memory_type: $memory_type,
            importance: $importance,
            foresight: $foresight,
            perspective: $perspective,
            source: $source,
            q_value: $importance,
            access_count: 0,
            epistemic_tier: $epistemic_tier,
            last_accessed: $timestamp,
            created_at: $timestamp,
            context_tags: $context_tags,
            timestamp: $timestamp,
            content_preview: $preview,
            token_cost: $token_cost{extra_clauses}
        }})
        RETURN {{
            memory_id: m.memory_id,
            content: m.content,
            memory_type: m.memory_type,
            importance: m.importance,
            foresight: m.foresight,
            perspective: m.perspective,
            q_value: m.q_value,
            timestamp: m.timestamp,
            context_tags: m.context_tags,
            labels: labels(m)
        }} as m
        """
        results = ctx.db.execute_query(
            query,
            memory_id=memory_id,
            epistemic_tier=epistemic_tier,
            content=content,
            memory_type=memory_type,
            importance=importance,
            foresight=foresight,
            perspective=perspective,
            source=source,
            context_tags=context_tags,
            timestamp=timestamp.isoformat(),
            preview=preview,
            token_cost=token_cost,
            **extra_params,
        )

    # Authorship node: (memory)-[:CREATED_BY]->(:Agent {name: source)
    if source:
        # Non-fatal: the memory is already written, so a failed edge must not
        # report the create as failed (a retry would duplicate the memory).
        try:
            ctx.db.execute_query(
                """
                MATCH (m:Memory {memory_id: $memory_id})
                MERGE (a:Agent {name: $source})
                MERGE (m)-[:CREATED_BY]->(a)
                """,
                memory_id=memory_id,
                source=source,
            )
        except Exception as e:
            print(f"⚠️ CREATED_BY edge failed for {memory_id}: {e}", file=sys.stderr)

    # Auto-link to similar memories via vector search
    links_created = 0
    if embedding:
        links_created = auto_link_memory(memory_id, embedding, ctx.db.driver)

    # Publish to Kafka if enabled
    if ctx.enable_kafka and ctx.kafka_producer:
        try:
            from .events import DomainType, EventType, MemoryEvent

            event = MemoryEvent(
                event_type=EventType.MEMORY_CREATED,
                domain=DomainType.MEMORY,
                memory_id=memory_id,
                content=content,
                memory_type=memory_type,
                importance=importance,
                context_tags=context_tags,
            )
            await ctx.kafka_producer.publish_memory_event(event)
            print(f"✅ Published memory event to Kafka: {memory_id}", file=sys.stderr)
        except Exception as e:
            print(f"⚠️ Kafka publish failed: {e}", file=sys.stderr)

    # Answerability flywheel: queue the new engram for leak/recovery probing
    # (drain with: engram-answerability --drain). Fail-silent telemetry —
    # never allowed to affect the write itself. ENGRAM_ANSWERABILITY=0 disables.
    try:
        from .answerability import enqueue as _abq_enqueue
        answerability_queued = _abq_enqueue(memory_id, memory_type=memory_type)
    except Exception:
        answerability_queued = False

    duration_ms = (time.time() - start_time) * 1000
    result_data = {
        "success": True,
        "tool": "create_memory",
        "results": results[0] if results else None,
        "kafka_enabled": ctx.enable_kafka,
        "embedding_generated": embedding is not None,
        "embedding_dimensions": len(embedding) if embedding else None,
        "auto_linked": links_created,
        "foresight_set": bool(foresight),
        "perspective_set": bool(perspective),
        "answerability_queued": answerability_queued,
        "token_cost": token_cost,
        "note": (
            "Memory created with auto-embedding, auto-linking to similar memories, and Kafka event publishing"
            if embedding is not None
            else "Memory created WITHOUT embedding (service error or timeout) - not visible to vector search; re-run embedding backfill or update_memory with regenerate_embedding=true"
        ),
    }

    # Publish lifecycle event (no-op unless a publisher is wired)
    await ctx.publish_event("create_memory", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _update_memory(ctx: WriteContext, arguments: dict, start_time: float) -> types.CallToolResult:
    memory_id = ParamCoercer.to_string(arguments.get("memory_id"), "")
    if not memory_id:
        return types.CallToolResult(
            content=[
                {"type": "text", "text": json.dumps({"success": False, "error": "memory_id is required"})}
            ],
            _meta=_RESULT_META,
        )

    # Check memory exists
    check_query = "MATCH (m) WHERE m.memory_id = $memory_id RETURN m.memory_id as id, m.content as content"
    existing = ctx.db.execute_query(check_query, memory_id=memory_id)
    if not existing:
        return types.CallToolResult(
            content=[
                {
                    "type": "text",
                    "text": json.dumps({"success": False, "error": f"Memory not found: {memory_id}"}),
                }
            ],
            _meta=_RESULT_META,
        )

    # Build SET clauses for provided fields only
    set_clauses = []
    params = {"memory_id": memory_id}
    updated_fields = []

    new_content = arguments.get("content")
    if new_content is not None:
        set_clauses.append("m.content = $content")
        set_clauses.append("m.preview = $preview")
        params["content"] = new_content
        params["preview"] = (new_content[:100] + "...") if len(new_content) > 100 else new_content
        updated_fields.append("content")

    new_type = arguments.get("memory_type")
    if new_type is not None:
        set_clauses.append("m.memory_type = $memory_type")
        params["memory_type"] = new_type
        updated_fields.append("memory_type")

    new_importance = arguments.get("importance")
    if new_importance is not None:
        imp = ParamCoercer.to_number(new_importance, None, min_val=0, max_val=1)
        if imp is not None:
            set_clauses.append("m.importance = $importance")
            set_clauses.append("m.q_value = $importance")
            params["importance"] = imp
            updated_fields.append("importance")

    new_foresight = arguments.get("foresight")
    if new_foresight is not None:
        set_clauses.append("m.foresight = $foresight")
        params["foresight"] = new_foresight
        updated_fields.append("foresight")

    new_perspective = arguments.get("perspective")
    if new_perspective is not None:
        set_clauses.append("m.perspective = $perspective")
        params["perspective"] = new_perspective
        updated_fields.append("perspective")

    new_tags = arguments.get("context_tags")
    if new_tags is not None:
        tags = ParamCoercer.to_list(new_tags, [])
        set_clauses.append("m.context_tags = $context_tags")
        params["context_tags"] = tags
        updated_fields.append("context_tags")

    new_status = arguments.get("status")
    if new_status is not None:
        set_clauses.append("m.status = $status")
        params["status"] = new_status
        updated_fields.append("status")

    new_tier = arguments.get("epistemic_tier")
    if new_tier is not None:
        tier = ParamCoercer.to_string(new_tier, "").upper().strip()
        if tier in ("T1", "T2", "T3", "T4", "T5"):
            set_clauses.append("m.epistemic_tier = $epistemic_tier")
            params["epistemic_tier"] = tier
            updated_fields.append("epistemic_tier")

    # Always update modified timestamp
    set_clauses.append("m.updated_at = $updated_at")
    params["updated_at"] = datetime.utcnow().isoformat()

    if not updated_fields:
        return types.CallToolResult(
            content=[
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "success": False,
                            "error": "No fields to update. Provide at least one of: content, memory_type, importance, foresight, perspective, context_tags, status, epistemic_tier",
                        }
                    ),
                }
            ],
            _meta=_RESULT_META,
        )

    # Execute update
    update_query = f"""
    MATCH (m) WHERE m.memory_id = $memory_id
    SET {", ".join(set_clauses)}
    RETURN {{
        memory_id: m.memory_id,
        content: m.content,
        memory_type: m.memory_type,
        importance: m.importance,
        foresight: m.foresight,
        perspective: m.perspective,
        context_tags: m.context_tags,
        status: m.status,
        updated_at: m.updated_at,
        labels: labels(m)
    }} as m
    """
    results = ctx.db.execute_query(update_query, **params)

    # Regenerate embedding if content changed or explicitly requested
    embedding_regenerated = False
    regen = arguments.get("regenerate_embedding")
    should_regen = (new_content is not None) or (regen is not None and ParamCoercer.to_bool(regen, False))

    if should_regen:
        embedding = _request_embedding(new_content or existing[0].get("content", ""))
        if embedding:
            ctx.db.execute_query(
                "MATCH (m) WHERE m.memory_id = $memory_id SET m.embedding = $embedding, m.neural_embedding = $embedding",
                memory_id=memory_id,
                embedding=embedding,
            )
            embedding_regenerated = True

    # Publish to Kafka
    if ctx.enable_kafka and ctx.kafka_producer:
        try:
            from .events import DomainType, EventType, MemoryEvent

            event = MemoryEvent(
                event_type=EventType.MEMORY_UPDATED,
                domain=DomainType.MEMORY,
                memory_id=memory_id,
                content=f"Updated fields: {', '.join(updated_fields)}",
                memory_type=new_type or "update",
                importance=ParamCoercer.to_number(new_importance, 0.5, min_val=0, max_val=1),
            )
            await ctx.kafka_producer.publish_memory_event(event)
        except Exception as e:
            print(f"⚠️ Kafka publish failed: {e}", file=sys.stderr)

    duration_ms = (time.time() - start_time) * 1000
    result_data = {
        "success": True,
        "tool": "update_memory",
        "memory_id": memory_id,
        "updated_fields": updated_fields,
        "results": results[0] if results else None,
        "embedding_regenerated": embedding_regenerated,
        "kafka_enabled": ctx.enable_kafka,
        "note": "Memory updated in-place. Graph relationships and position preserved.",
    }

    await ctx.publish_event("update_memory", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


async def _auto_create_predicted_links(ctx: WriteContext, arguments: dict, start_time: float) -> types.CallToolResult:
    source_memory_id = arguments.get("source_memory_id")
    min_confidence = ParamCoercer.to_number(arguments.get("min_confidence"), 0.8, min_val=0, max_val=1)
    max_links = ParamCoercer.to_int(arguments.get("max_links"), 5, min_val=1, max_val=20)
    dry_run = ParamCoercer.to_bool(arguments.get("dry_run"), False)

    # First verify source memory exists
    verify_query = """
    MATCH (m:Memory {memory_id: $memory_id})
    RETURN m.memory_id as memory_id, m.content as content
    """
    verify_result = ctx.db.execute_query(verify_query, memory_id=source_memory_id)
    if not verify_result:
        return types.CallToolResult(
            content=[
                {
                    "type": "text",
                    "text": json.dumps(
                        {"success": False, "error": f"Source memory not found: {source_memory_id}"},
                        indent=2,
                    ),
                }
            ],
            _meta=_RESULT_META,
        )

    # Find candidate memories using graph structure
    # Look for memories that share neighbors but aren't directly connected
    candidates_query = """
    MATCH (source:Memory {memory_id: $source_id})-[:SEMANTIC_SIMILARITY]-(neighbor)-[:SEMANTIC_SIMILARITY]-(candidate:Memory)
    WHERE candidate.memory_id <> $source_id
      AND NOT (source)-[:SEMANTIC_SIMILARITY]-(candidate)
      AND NOT (source)-[:PREDICTED_LINK]-(candidate)
    WITH candidate, count(DISTINCT neighbor) as shared_neighbors
    ORDER BY shared_neighbors DESC
    LIMIT $limit
    RETURN candidate.memory_id as memory_id,
           candidate.content as content,
           candidate.memory_type as memory_type,
           candidate.importance as importance,
           shared_neighbors
    """
    candidates = ctx.db.execute_query(candidates_query, source_id=source_memory_id, limit=max_links * 2)

    # Calculate confidence based on shared neighbors
    # More shared neighbors = higher confidence
    max_shared = max([c.get("shared_neighbors", 1) for c in candidates]) if candidates else 1
    max_shared = max(max_shared, 1)

    predicted_links = []
    created_links = []

    for c in candidates:
        shared = c.get("shared_neighbors", 0)
        # Confidence: normalized shared neighbors (0.5 to 1.0 range)
        confidence = 0.5 + (0.5 * (shared / max_shared))

        if confidence >= min_confidence and len(predicted_links) < max_links:
            link_info = {
                "target_memory_id": c.get("memory_id"),
                "target_preview": (c.get("content") or "")[:100] + "...",
                "target_type": c.get("memory_type"),
                "confidence": round(confidence, 3),
                "shared_neighbors": shared,
            }
            predicted_links.append(link_info)

            # Create the link if not dry run
            if not dry_run:
                create_query = """
                MATCH (source:Memory {memory_id: $source_id})
                MATCH (target:Memory {memory_id: $target_id})
                MERGE (source)-[r:PREDICTED_LINK]->(target)
                SET r.confidence = $confidence,
                    r.shared_neighbors = $shared,
                    r.created_at = datetime(),
                    r.auto_created = true
                RETURN r
                """
                try:
                    ctx.db.execute_query(
                        create_query,
                        source_id=source_memory_id,
                        target_id=c.get("memory_id"),
                        confidence=confidence,
                        shared=shared,
                    )
                    created_links.append(c.get("memory_id"))
                except Exception as e:
                    link_info["create_error"] = str(e)

    duration_ms = (time.time() - start_time) * 1000
    result_data = {
        "success": True,
        "tool": "auto_create_predicted_links",
        "source_memory_id": source_memory_id,
        "dry_run": dry_run,
        "min_confidence": min_confidence,
        "predicted_links": predicted_links,
        "links_created": len(created_links) if not dry_run else 0,
        "candidates_evaluated": len(candidates),
        "note": "Links created based on graph structure analysis"
        if not dry_run
        else "Dry run - no links created",
    }

    await ctx.publish_event("auto_create_predicted_links", arguments, result_data, duration_ms)

    return types.CallToolResult(
        content=[{"type": "text", "text": json.dumps(result_data, indent=2, default=str)}],
        _meta=_RESULT_META,
    )


HANDLERS = {
    "create_memory": _create_memory,
    "update_memory": _update_memory,
    "auto_create_predicted_links": _auto_create_predicted_links,
}
