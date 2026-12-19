"""MAGMA: Multi-Graph Agentic Memory Architecture.

Implements the MAGMA paper (arXiv:2601.03236) for engram recall:
  1. Intent Classifier — route queries to WHY/WHEN/ENTITY/GENERAL
  2. Multi-Signal Anchoring — vector + keyword + recency fused via RRF
  3. Adaptive Beam Traversal — intent-weighted graph expansion
  4. Narrative Synthesis — intent-aware ordering and token budgeting

All functions accept memory_label, id_field, timestamp_field so the same
code works with any node schema (e.g. Memory/memory_id/timestamp).
"""

import logging
import math
import os
import random
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

import httpx

log = logging.getLogger("magma")

# Feature flags for toggling recall signals (all on by default).
def _ff_enabled(feature: str) -> bool:
    return os.environ.get(f"ENGRAM_MAGMA_{feature}", "1").strip().lower() not in ("0", "false", "no", "off")


# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
_EMBEDDINGS_URL_DEFAULT = os.environ.get("EMBEDDINGS_URL", "http://localhost:8082")
_EMBEDDINGS_API_KEY = os.environ.get("EMBEDDINGS_API_KEY", "")
_EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "qwen3-embedding")
_MAX_TOKENS = 4000
_BEAM_WIDTH = 5
_MAX_DEPTH = 2

# Phase 1: Diversity tracking for ACT-R penalty (rolling window per session)
_recent_retrievals: list[str] = []
_MAX_RECENT_RETRIEVALS = 10


# ---------------------------------------------------------------------------
# 1. Intent Classifier
# ---------------------------------------------------------------------------


class QueryIntent(Enum):
    WHY = "WHY"
    WHEN = "WHEN"
    ENTITY = "ENTITY"
    GENERAL = "GENERAL"


# Compiled regex patterns for intent classification
_WHY_PATTERNS = re.compile(
    r"\b(why|cause[ds]?|because|led\s+to|reason|resulted?\s+in|enabled|trigger)"
    r"\b",
    re.IGNORECASE,
)
_WHEN_PATTERNS = re.compile(
    r"\b(when|before|after|between|timeline|recent|yesterday|last\s+week"
    r"|chronolog|sequence|first|then|next|previous)\b",
    re.IGNORECASE,
)
_ENTITY_PATTERNS = re.compile(
    r"\b(about|everything\s+about|who\s+is|what\s+is|tell\s+me\s+about)\b",
    re.IGNORECASE,
)
_CAPITALIZED_NOUN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")


def classify_intent(query: str) -> tuple[QueryIntent, float]:
    """Classify a query into an intent with confidence score."""
    why_hits = len(_WHY_PATTERNS.findall(query))
    when_hits = len(_WHEN_PATTERNS.findall(query))
    entity_hits = len(_ENTITY_PATTERNS.findall(query))
    cap_nouns = len(_CAPITALIZED_NOUN.findall(query))

    # Score each intent
    scores = {
        QueryIntent.WHY: why_hits * 2.0,
        QueryIntent.WHEN: when_hits * 2.0,
        QueryIntent.ENTITY: entity_hits * 1.5 + (cap_nouns * 0.5 if entity_hits else 0),
    }

    best = max(scores, key=scores.get)
    best_score = scores[best]

    if best_score < 1.0:
        return QueryIntent.GENERAL, 0.5

    total = sum(scores.values()) or 1.0
    confidence = min(0.95, 0.5 + (best_score / total) * 0.45)
    return best, confidence


# ---------------------------------------------------------------------------
# 2. Multi-Signal Anchoring with RRF
# ---------------------------------------------------------------------------


@dataclass
class AnchorMemory:
    """A memory node retrieved during the anchoring phase."""

    node_id: str
    content: str
    memory_type: str
    importance: float
    timestamp: str
    rrf_score: float = 0.0
    embedding: list[float] | None = None
    q_value: float = 0.5
    foresight: str = ""
    activation: float = 0.0


def _rrf_fuse(ranked_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion across multiple ranked lists of IDs.

    RRF(d) = sum(1 / (k + rank)) for each list where d appears.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def _activation_score(
    node_data: dict,
    node_id: str,
    now: datetime | None = None,
    recent_retrievals: list[str] | None = None,
) -> float:
    """ACT-R-inspired activation scoring with diversity penalty.

    A(m) = decay(t) + frequency(n) + similarity(q,m) + noise(σ) + diversity_penalty

    Source: ACM HAI 2025 (ACT-R Cognitive Architecture), with ACT-R decay, q-value, and foresight signals.
    """
    if now is None:
        now = datetime.now(UTC)

    # Time decay (logarithmic) — more recent = higher score
    last_accessed = node_data.get("last_accessed", "")
    if last_accessed:
        ts = _parse_timestamp(last_accessed)
        age_hours = max((now - ts).total_seconds() / 3600, 1)
    else:
        age_hours = 720  # ~30 days default for untracked memories
    decay = -0.5 * math.log(max(age_hours, 1))

    # Frequency boost — more frequently accessed = more useful
    access_count = node_data.get("access_count", 0) or 0
    frequency = 0.3 * math.log(access_count + 1)

    # Base similarity proxy (importance as stand-in when no embedding cosine available)
    importance = node_data.get("importance", 0.5) or 0.5
    similarity = 0.5 * float(importance)

    # Gaussian noise for exploration (prevents deterministic loops)
    noise = random.gauss(0, 0.05)

    # Diversity penalty — prevent echo chambers
    # Penalize memories retrieved in last N queries to ensure exploration
    diversity_penalty = 0.0
    if recent_retrievals and node_id in recent_retrievals:
        recency_idx = recent_retrievals.index(node_id)
        diversity_penalty = -0.15 * (1 / (recency_idx + 1))  # Stronger for more recent

    return decay + frequency + similarity + noise + diversity_penalty


async def _generate_query_embedding(
    query: str,
    llama_url: str = "",
    model: str = "",
) -> list[float] | None:
    """Generate embedding for a query via llama-server."""
    url = llama_url or _EMBEDDINGS_URL_DEFAULT
    api_key = _EMBEDDINGS_API_KEY
    mdl = model or _EMBEDDING_MODEL
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            resp = await client.post(
                f"{url}/v1/embeddings",
                headers=headers,
                json={"model": mdl, "input": query[:8000]},
            )
            if resp.status_code == 200:
                items = resp.json().get("data", [])
                if items and items[0].get("embedding"):
                    return items[0]["embedding"]
    except Exception as e:
        log.warning(f"Query embedding failed: {e}")
    return None


async def anchor_memories(
    driver,
    query: str,
    top_k: int = 10,
    memory_label: str = "Memory",
    id_field: str = "memory_id",
    timestamp_field: str = "timestamp",
    llama_url: str = "",
    embedding_model: str = "",
) -> list[AnchorMemory]:
    """Find anchor memories via 6-signal RRF fusion.

    Phase 1 Enhancement: Original 3 signals (vector, keyword, recency) plus:
      Signal 4: Q-value ranking (MemRL — arXiv:2601.03192)
      Signal 5: Foresight matching (EverMemOS — arXiv:2601.02163)
      Signal 6: ACT-R activation scoring (ACM HAI 2025) with diversity penalty
    """
    global _recent_retrievals

    vector_ids: list[str] = []
    keyword_ids: list[str] = []
    recency_ids: list[str] = []
    q_value_ids: list[str] = []
    foresight_ids: list[str] = []
    activation_ids: list[str] = []
    node_data: dict[str, dict] = {}

    # Extended field list for Phase 1 fields
    _extra_fields = (
        "m.q_value AS q_value, m.foresight AS foresight, "
        "m.access_count AS access_count, m.last_accessed AS last_accessed"
    )

    def _store_node(nid: str, r, ts_key: str = "ts"):
        """Helper to store node data with Phase 1 fields."""
        if nid not in node_data:
            node_data[nid] = {
                "content": r.get("content", ""),
                "memory_type": r.get("memory_type", ""),
                "importance": r.get("importance", 0.5),
                "timestamp": str(r.get(ts_key, "")),
                "q_value": r.get("q_value", 0.5) or 0.5,
                "foresight": r.get("foresight", "") or "",
                "access_count": r.get("access_count", 0) or 0,
                "last_accessed": str(r.get("last_accessed", "")),
            }

    # --- Signal 1: Vector search ---
    query_embedding = await _generate_query_embedding(query, llama_url, embedding_model)
    if query_embedding:
        with driver.session() as s:
            try:
                result = s.run(
                    "CALL vector_search.search($idx, $k, $emb) "
                    "YIELD node, similarity "
                    "RETURN node, similarity "
                    "ORDER BY similarity DESC",
                    idx="memory_embedding_idx",
                    k=top_k * 2,
                    emb=query_embedding,
                )
                for r in result:
                    node = r["node"]
                    nid = node.get(id_field, "")
                    if nid:
                        vector_ids.append(nid)
                        if nid not in node_data:
                            node_data[nid] = {
                                "content": node.get("content", ""),
                                "memory_type": node.get("memory_type", ""),
                                "importance": node.get("importance", 0.5),
                                "timestamp": str(node.get(timestamp_field, "")),
                                "q_value": node.get("q_value", 0.5) or 0.5,
                                "foresight": node.get("foresight", "") or "",
                                "access_count": node.get("access_count", 0) or 0,
                                "last_accessed": str(node.get("last_accessed", "")),
                            }
            except Exception as e:
                log.info(f"Vector search unavailable: {e}")

    # --- Signal 2: Keyword matching ---
    words = [w.strip() for w in query.lower().split() if len(w.strip()) > 2]
    if not words:
        words = [query.lower()]
    word_params = {f"w{i}": w for i, w in enumerate(words)}
    conditions = " OR ".join(f"toLower(m.content) CONTAINS $w{i}" for i in range(len(words)))

    with driver.session() as s:
        result = s.run(
            f"MATCH (m:{memory_label}) "
            f"WHERE {conditions} "
            f"RETURN m.{id_field} AS id, m.content AS content, "
            f"       m.memory_type AS memory_type, m.importance AS importance, "
            f"       m.{timestamp_field} AS ts, {_extra_fields} "
            f"ORDER BY m.importance DESC "
            f"LIMIT $lim",
            **word_params,
            lim=top_k * 2,
        )
        for r in result:
            nid = r["id"]
            if nid:
                keyword_ids.append(nid)
                _store_node(nid, r)

    # --- Signal 3: Temporal recency ---
    with driver.session() as s:
        result = s.run(
            f"MATCH (m:{memory_label}) "
            f"WHERE m.{timestamp_field} IS NOT NULL "
            f"RETURN m.{id_field} AS id, m.content AS content, "
            f"       m.memory_type AS memory_type, m.importance AS importance, "
            f"       m.{timestamp_field} AS ts, {_extra_fields} "
            f"ORDER BY toString(m.{timestamp_field}) DESC "
            f"LIMIT $lim",
            lim=top_k * 2,
        )
        for r in result:
            nid = r["id"]
            if nid:
                recency_ids.append(nid)
                _store_node(nid, r)

    # --- Signal 4: Q-value ranking (MemRL) ---
    # Memories with highest utility scores from reinforcement learning feedback
    if _ff_enabled("ENABLE_Q_VALUES"):
        with driver.session() as s:
            result = s.run(
                f"MATCH (m:{memory_label}) "
                f"WHERE m.q_value IS NOT NULL AND m.q_value > 0 "
                f"RETURN m.{id_field} AS id, m.content AS content, "
                f"       m.memory_type AS memory_type, m.importance AS importance, "
                f"       m.{timestamp_field} AS ts, {_extra_fields} "
                f"ORDER BY m.q_value DESC "
                f"LIMIT $lim",
                lim=top_k * 2,
            )
            for r in result:
                nid = r["id"]
                if nid:
                    q_value_ids.append(nid)
                    _store_node(nid, r)

    # --- Signal 5: Foresight matching (EverMemOS) ---
    # Memories whose foresight signal predicted relevance for this query context
    if _ff_enabled("ENABLE_FORESIGHT"):
        foresight_conditions = " OR ".join(f"toLower(m.foresight) CONTAINS $w{i}" for i in range(len(words)))
        with driver.session() as s:
            result = s.run(
                f"MATCH (m:{memory_label}) "
                f"WHERE m.foresight IS NOT NULL AND m.foresight <> '' "
                f"  AND ({foresight_conditions}) "
                f"RETURN m.{id_field} AS id, m.content AS content, "
                f"       m.memory_type AS memory_type, m.importance AS importance, "
                f"       m.{timestamp_field} AS ts, {_extra_fields} "
                f"ORDER BY m.importance DESC "
                f"LIMIT $lim",
                **word_params,
                lim=top_k * 2,
            )
            for r in result:
                nid = r["id"]
                if nid:
                    foresight_ids.append(nid)
                    _store_node(nid, r)

    # --- Signal 6: ACT-R Activation scoring ---
    # Compute activation for all candidate memories, rank by activation
    if _ff_enabled("ENABLE_ACT_R_DECAY"):
        now = datetime.now(UTC)
        activation_scores: dict[str, float] = {}
        for nid, data in node_data.items():
            activation_scores[nid] = _activation_score(data, nid, now=now, recent_retrievals=_recent_retrievals)
        # Sort by activation descending to create ranked list
        activation_ids = sorted(activation_scores, key=activation_scores.get, reverse=True)

    # --- 6-Signal RRF Fusion ---
    rrf_scores = _rrf_fuse(
        [
            vector_ids,  # Signal 1: semantic similarity
            keyword_ids,  # Signal 2: keyword match
            recency_ids,  # Signal 3: temporal recency
            q_value_ids,  # Signal 4: MemRL utility (NEW)
            foresight_ids,  # Signal 5: foresight prediction (NEW)
            activation_ids,  # Signal 6: ACT-R activation (NEW)
        ]
    )
    sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    # Update diversity tracking (rolling window of last 10 retrievals)
    for nid in sorted_ids:
        if nid in _recent_retrievals:
            _recent_retrievals.remove(nid)
        _recent_retrievals.insert(0, nid)
    _recent_retrievals[:] = _recent_retrievals[:_MAX_RECENT_RETRIEVALS]

    anchors = []
    for nid in sorted_ids:
        data = node_data.get(nid, {})
        anchors.append(
            AnchorMemory(
                node_id=nid,
                content=data.get("content", ""),
                memory_type=data.get("memory_type", ""),
                importance=data.get("importance", 0.5),
                timestamp=data.get("timestamp", ""),
                rrf_score=rrf_scores[nid],
                q_value=data.get("q_value", 0.5),
                foresight=data.get("foresight", ""),
                activation=activation_scores.get(nid, 0.0),
            )
        )

    log.info(
        f"MAGMA anchoring: {len(vector_ids)} vector, {len(keyword_ids)} keyword, "
        f"{len(recency_ids)} recency, {len(q_value_ids)} q-value, "
        f"{len(foresight_ids)} foresight, {len(activation_ids)} ACT-R → "
        f"{len(anchors)} anchors"
    )

    return anchors


# ---------------------------------------------------------------------------
# 3. Adaptive Beam Traversal
# ---------------------------------------------------------------------------

# Intent weights: how much each edge type contributes per intent
INTENT_WEIGHTS: dict[QueryIntent, dict[str, float]] = {
    QueryIntent.WHY: {
        "CAUSED": 0.60,
        "SEMANTIC_SIMILARITY": 0.15,
        "NEXT": 0.10,
        "MENTIONS": 0.15,
    },
    QueryIntent.WHEN: {
        "NEXT": 0.65,
        "SEMANTIC_SIMILARITY": 0.10,
        "CAUSED": 0.10,
        "MENTIONS": 0.15,
    },
    QueryIntent.ENTITY: {
        "MENTIONS": 0.70,
        "SEMANTIC_SIMILARITY": 0.15,
        "NEXT": 0.05,
        "CAUSED": 0.10,
    },
    QueryIntent.GENERAL: {
        "SEMANTIC_SIMILARITY": 0.40,
        "NEXT": 0.20,
        "CAUSED": 0.20,
        "MENTIONS": 0.20,
    },
}

# All traversable edge types
_ALL_EDGE_TYPES = (
    "SEMANTIC_SIMILARITY|NEXT|CAUSED|MENTIONS|RELATES_TO|FOLLOWS"
    "|NEURAL_SIMILAR|TECHNICAL_SYNAPSE|WISDOM_BRIDGE|SOLUTION_CHAIN"
)


@dataclass
class TraversalNode:
    """A node discovered during beam traversal."""

    node_id: str
    content: str
    memory_type: str
    importance: float
    timestamp: str
    score: float = 0.0
    depth: int = 0
    path: list[str] = field(default_factory=list)


def _edge_weight(edge_type: str, intent: QueryIntent) -> float:
    """Get the intent-adjusted weight for an edge type."""
    weights = INTENT_WEIGHTS.get(intent, INTENT_WEIGHTS[QueryIntent.GENERAL])
    # Map specialized edge types to their base category
    type_map = {
        "NEURAL_SIMILAR": "SEMANTIC_SIMILARITY",
        "TECHNICAL_SYNAPSE": "SEMANTIC_SIMILARITY",
        "WISDOM_BRIDGE": "SEMANTIC_SIMILARITY",
        "SOLUTION_CHAIN": "CAUSED",
        "RELATES_TO": "SEMANTIC_SIMILARITY",
        "FOLLOWS": "NEXT",
    }
    base = type_map.get(edge_type, edge_type)
    return weights.get(base, 0.1)


async def beam_traverse(
    driver,
    anchors: list[AnchorMemory],
    intent: QueryIntent,
    beam_width: int = _BEAM_WIDTH,
    max_depth: int = _MAX_DEPTH,
    memory_label: str = "Memory",
    id_field: str = "memory_id",
    timestamp_field: str = "timestamp",
) -> list[TraversalNode]:
    """Expand from anchor memories using intent-weighted beam traversal."""

    visited: set[str] = set()
    all_nodes: dict[str, TraversalNode] = {}

    # Initialize beam with anchors
    beam: list[TraversalNode] = []
    for anchor in anchors:
        node = TraversalNode(
            node_id=anchor.node_id,
            content=anchor.content,
            memory_type=anchor.memory_type,
            importance=anchor.importance,
            timestamp=anchor.timestamp,
            score=anchor.rrf_score,
            depth=0,
            path=[anchor.node_id],
        )
        beam.append(node)
        all_nodes[anchor.node_id] = node
        visited.add(anchor.node_id)

    # Expand beam up to max_depth
    for depth in range(1, max_depth + 1):
        if not beam:
            break

        # Collect IDs to expand from
        expand_ids = [n.node_id for n in beam[:beam_width]]
        if not expand_ids:
            break

        # Single Cypher query to get all neighbors of current beam
        candidates: list[TraversalNode] = []
        with driver.session() as s:
            result = s.run(
                f"UNWIND $ids AS src_id "
                f"MATCH (src:{memory_label} {{{id_field}: src_id}})"
                f"-[r:{_ALL_EDGE_TYPES}]-(neighbor:{memory_label}) "
                f"WHERE neighbor.{id_field} IS NOT NULL "
                f"RETURN src_id, "
                f"       neighbor.{id_field} AS nid, "
                f"       neighbor.content AS content, "
                f"       neighbor.memory_type AS mtype, "
                f"       neighbor.importance AS imp, "
                f"       neighbor.{timestamp_field} AS ts, "
                f"       type(r) AS etype, "
                f"       COALESCE(r.score, r.similarity, r.weight, r.confidence, 0.5) AS escore",
                ids=expand_ids,
            )
            for r in result:
                nid = r["nid"]
                if nid in visited:
                    continue

                src_id = r["src_id"]
                parent = all_nodes.get(src_id)
                parent_score = parent.score if parent else 0.0

                edge_type = r["etype"]
                edge_score = r["escore"] or 0.5
                imp = r["imp"] or 0.5

                # Score: intent_weight * edge_score * (0.5 + 0.5 * importance)
                w = _edge_weight(edge_type, intent)
                node_score = parent_score + w * edge_score * (0.5 + 0.5 * imp)

                node = TraversalNode(
                    node_id=nid,
                    content=r.get("content", ""),
                    memory_type=r.get("mtype", ""),
                    importance=imp,
                    timestamp=str(r.get("ts", "")),
                    score=node_score,
                    depth=depth,
                    path=(parent.path if parent else []) + [nid],
                )
                candidates.append(node)

        # For ENTITY intent: also traverse Memory -> Entity <- Memory paths
        if intent == QueryIntent.ENTITY and expand_ids:
            with driver.session() as s:
                result = s.run(
                    f"UNWIND $ids AS src_id "
                    f"MATCH (src:{memory_label} {{{id_field}: src_id}})"
                    f"-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(neighbor:{memory_label}) "
                    f"WHERE neighbor.{id_field} IS NOT NULL "
                    f"  AND neighbor.{id_field} <> src_id "
                    f"RETURN src_id, "
                    f"       neighbor.{id_field} AS nid, "
                    f"       neighbor.content AS content, "
                    f"       neighbor.memory_type AS mtype, "
                    f"       neighbor.importance AS imp, "
                    f"       neighbor.{timestamp_field} AS ts, "
                    f"       e.name AS entity_name",
                    ids=expand_ids,
                )
                for r in result:
                    nid = r["nid"]
                    if nid in visited:
                        continue
                    src_id = r["src_id"]
                    parent = all_nodes.get(src_id)
                    parent_score = parent.score if parent else 0.0
                    imp = r["imp"] or 0.5
                    # Entity co-mention gets high weight for ENTITY intent
                    node_score = parent_score + 0.70 * 0.7 * (0.5 + 0.5 * imp)
                    node = TraversalNode(
                        node_id=nid,
                        content=r.get("content", ""),
                        memory_type=r.get("mtype", ""),
                        importance=imp,
                        timestamp=str(r.get("ts", "")),
                        score=node_score,
                        depth=depth,
                        path=(parent.path if parent else []) + [nid],
                    )
                    candidates.append(node)

        # Deduplicate and select top beam_width
        for c in candidates:
            if c.node_id not in visited:
                existing = all_nodes.get(c.node_id)
                if existing is None or c.score > existing.score:
                    all_nodes[c.node_id] = c
                visited.add(c.node_id)

        # Next beam = best unseen candidates
        beam = sorted(candidates, key=lambda n: n.score, reverse=True)[:beam_width]

    return sorted(all_nodes.values(), key=lambda n: n.score, reverse=True)


# ---------------------------------------------------------------------------
# 4. Narrative Synthesis
# ---------------------------------------------------------------------------


def _parse_timestamp(ts) -> datetime:
    """Best-effort parse of various timestamp formats (str or datetime)."""
    _EPOCH = datetime.min.replace(tzinfo=UTC)
    if not ts:
        return _EPOCH
    # Already a datetime — just ensure it's tz-aware
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=UTC)
    ts_str = str(ts)
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except (ValueError, AttributeError):
        return _EPOCH


def synthesize_narrative(
    nodes: list[TraversalNode],
    intent: QueryIntent,
    max_tokens: int = _MAX_TOKENS,
) -> list[dict]:
    """Order and budget results based on intent.

    Returns list of dicts with: node_id, content, memory_type, importance,
    timestamp, score, depth, narrative_order.
    """
    if not nodes:
        return []

    # Order by intent
    if intent == QueryIntent.WHY:
        # Topological-ish: sort by timestamp (causes before effects)
        ordered = sorted(nodes, key=lambda n: _parse_timestamp(n.timestamp))
    elif intent == QueryIntent.WHEN:
        # Chronological
        ordered = sorted(nodes, key=lambda n: _parse_timestamp(n.timestamp))
    elif intent == QueryIntent.ENTITY:
        # Group by entity mentions would require entity data; fallback to importance
        ordered = sorted(nodes, key=lambda n: (-n.importance, -n.score))
    else:
        # GENERAL: by accumulated traversal score
        ordered = sorted(nodes, key=lambda n: -n.score)

    # Token budgeting: proportional allocation, ~4 chars per token estimate
    chars_budget = max_tokens * 4
    results = []
    chars_used = 0

    for i, node in enumerate(ordered):
        content = node.content
        # Estimate token contribution
        content_chars = len(content)
        if chars_used + content_chars > chars_budget and results:
            # Truncate remaining content to fit
            remaining = chars_budget - chars_used
            if remaining > 200:
                content = content[:remaining] + "...[truncated]"
            else:
                break

        results.append(
            {
                "node_id": node.node_id,
                "content": content,
                "memory_type": node.memory_type,
                "importance": node.importance,
                "timestamp": node.timestamp,
                "score": round(node.score, 4),
                "depth": node.depth,
                "narrative_order": i + 1,
            }
        )
        chars_used += len(content)

    return results


# ---------------------------------------------------------------------------
# 5. magma_search() — Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class MagmaResult:
    """Complete result from a MAGMA search."""

    query: str
    intent: QueryIntent
    intent_confidence: float
    anchors_count: int
    traversal_count: int
    results: list[dict]

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "intent": self.intent.value,
            "intent_confidence": round(self.intent_confidence, 3),
            "anchors_found": self.anchors_count,
            "nodes_traversed": self.traversal_count,
            "results": self.results,
            "result_count": len(self.results),
        }


async def magma_search(
    driver,
    query: str,
    max_results: int = 10,
    max_depth: int = _MAX_DEPTH,
    intent_hint: str | None = None,
    return_paths: bool = False,
    memory_label: str = "Memory",
    id_field: str = "memory_id",
    timestamp_field: str = "timestamp",
    llama_url: str = "",
    embedding_model: str = "",
) -> MagmaResult:
    """MAGMA search: classify -> embed -> anchor -> traverse -> synthesize.

    Args:
        driver: Neo4j/Memgraph driver
        query: Natural language query
        max_results: Maximum results to return
        max_depth: Maximum traversal depth (1-3)
        intent_hint: Override auto-classification ("WHY", "WHEN", "ENTITY", "GENERAL")
        return_paths: Include traversal paths in results
        memory_label: Graph node label (e.g. "Memory")
        id_field: Node ID property (e.g. "memory_id", "id")
        timestamp_field: Timestamp property (e.g. "timestamp", "created_at")
        llama_url: llama-server embedding URL
        embedding_model: Embedding model name
    """
    # 1. Classify intent
    if intent_hint and intent_hint.upper() in QueryIntent.__members__:
        intent = QueryIntent[intent_hint.upper()]
        confidence = 0.95
    else:
        intent, confidence = classify_intent(query)

    log.info(f"MAGMA query='{query[:60]}...' intent={intent.value} conf={confidence:.2f}")

    # 2. Find anchors via multi-signal RRF
    anchors = await anchor_memories(
        driver,
        query,
        top_k=max_results,
        memory_label=memory_label,
        id_field=id_field,
        timestamp_field=timestamp_field,
        llama_url=llama_url,
        embedding_model=embedding_model,
    )

    if not anchors:
        return MagmaResult(
            query=query,
            intent=intent,
            intent_confidence=confidence,
            anchors_count=0,
            traversal_count=0,
            results=[],
        )

    # 3. Beam traversal from anchors
    traversed = await beam_traverse(
        driver,
        anchors,
        intent,
        beam_width=_BEAM_WIDTH,
        max_depth=max_depth,
        memory_label=memory_label,
        id_field=id_field,
        timestamp_field=timestamp_field,
    )

    # 4. Synthesize narrative
    results = synthesize_narrative(traversed, intent, max_tokens=_MAX_TOKENS)

    # Trim to max_results
    results = results[:max_results]

    # Optionally strip paths for cleaner output
    if not return_paths:
        for r in results:
            r.pop("depth", None)

    # 5. Update Q-values for retrieved memories (MemRL reward signal)
    retrieved_ids = [r["node_id"] for r in results if "node_id" in r]
    if retrieved_ids:
        try:
            update_q_values_on_retrieval(
                driver,
                retrieved_ids,
                memory_label=memory_label,
                id_field=id_field,
            )
        except Exception as e:
            log.warning(f"Q-value update failed (non-fatal): {e}")

    return MagmaResult(
        query=query,
        intent=intent,
        intent_confidence=confidence,
        anchors_count=len(anchors),
        traversal_count=len(traversed),
        results=results,
    )


# ---------------------------------------------------------------------------
# 6. Q-Value Lifecycle (MemRL — arXiv:2601.03192)
# ---------------------------------------------------------------------------


def update_q_values_on_retrieval(
    driver,
    retrieved_ids: list[str],
    reward: float = 0.1,
    memory_label: str = "Memory",
    id_field: str = "memory_id",
) -> int:
    """Increment Q-values for memories that were successfully retrieved.

    Called after MAGMA search returns results. Each retrieved memory gets:
      q_value += reward (capped at 1.0)
      access_count += 1
      last_accessed = now
    """
    if not retrieved_ids:
        return 0
    with driver.session() as s:
        result = s.run(
            f"UNWIND $ids AS mid "
            f"MATCH (m:{memory_label} {{{id_field}: mid}}) "
            f"SET m.q_value = CASE WHEN m.q_value + $reward > 1.0 THEN 1.0 "
            f"                     ELSE COALESCE(m.q_value, 0.5) + $reward END, "
            f"    m.access_count = COALESCE(m.access_count, 0) + 1, "
            f"    m.last_accessed = toString(datetime()) "
            f"RETURN count(m) AS updated",
            ids=retrieved_ids,
            reward=reward,
        )
        count = result.single()["updated"]
        log.debug(f"Q-value increment: {count} memories updated (+{reward})")
        return count


def decay_unused_q_values(
    driver,
    decay_factor: float = 0.95,
    min_q: float = 0.01,
    hours_threshold: int = 72,
    memory_label: str = "Memory",
) -> int:
    """Decay Q-values for memories not accessed in the last N hours.

    Called during session end / sleep-time consolidation.
    q_value *= decay_factor (floored at min_q to avoid zeroing out)
    """
    with driver.session() as s:
        result = s.run(
            f"MATCH (m:{memory_label}) "
            f"WHERE m.q_value IS NOT NULL AND m.q_value > $min_q "
            f"  AND (m.last_accessed IS NULL OR "
            f"       duration.between(datetime(m.last_accessed), datetime()).hours > $hours) "
            f"SET m.q_value = CASE WHEN m.q_value * $decay < $min_q THEN $min_q "
            f"                     ELSE m.q_value * $decay END "
            f"RETURN count(m) AS decayed",
            decay=decay_factor,
            min_q=min_q,
            hours=hours_threshold,
        )
        count = result.single()["decayed"]
        log.info(f"Q-value decay: {count} memories decayed (factor={decay_factor})")
        return count


def clear_recent_retrievals():
    """Reset the diversity tracking window (call at session start)."""
    global _recent_retrievals
    _recent_retrievals.clear()
