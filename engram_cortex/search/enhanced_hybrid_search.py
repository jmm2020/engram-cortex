"""
Enhanced Hybrid Search Engine

Combines multiple retrieval and re-ranking strategies for optimal results:
1. Vector similarity (semantic understanding via embeddings)
2. BM25 keyword matching (exact term matching)
3. Importance/Recency boost (time-aware ranking)
4. Cross-encoder re-ranking (precise relevance scoring)
5. LLM re-ranking (for high-value queries)

Graph-native engram recall: fusion, boosts, typed-synapse association, plasticity.
"""

import collections
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import requests

from .hybrid_search import HybridSearchEngine, HybridSearchResult

logger = logging.getLogger(__name__)

# Cross-encoder model (loaded lazily)
_cross_encoder = None
_cross_encoder_model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_cross_encoder():
    """Lazy-load the cross-encoder re-ranking model (optional dependency).

    Degrades loudly, never silently: if sentence-transformers is missing or
    fails to import, every search logs a warning and ranks without re-ranking.

    ENGRAM_CE_REPAIR_IMPORT (default OFF) retries with the optional `kernels`
    package neutralised — some transformers/kernels version combinations fail
    at import ("Either a revision or a version must be specified"); kernels
    supplies fused-kernel acceleration only and is not needed to score
    query/document pairs.
    """
    global _cross_encoder, _cross_encoder_model_name
    _cross_encoder_model_name = os.getenv("ENGRAM_CE_MODEL", _cross_encoder_model_name)
    if _cross_encoder is None:
        try:
            from sentence_transformers import CrossEncoder

            logger.info(f"Loading cross-encoder model: {_cross_encoder_model_name}")
            _cross_encoder = CrossEncoder(_cross_encoder_model_name, max_length=512)
            logger.info("Cross-encoder loaded successfully")
        except ImportError:
            logger.warning("sentence-transformers not installed, cross-encoder disabled")
        except Exception as e:
            _repair = os.getenv("ENGRAM_CE_REPAIR_IMPORT", "").strip().lower() in (
                "1", "true", "yes", "on")
            if not _repair:
                logger.error(
                    "Failed to load cross-encoder: %s — RE-RANKING IS SKIPPED. "
                    "Set ENGRAM_CE_REPAIR_IMPORT=1 to retry with `kernels` neutralised.",
                    e,
                )
                return None
            try:
                import sys
                sys.modules["kernels"] = None  # neutralise the broken optional dep
                from sentence_transformers import CrossEncoder

                _cross_encoder = CrossEncoder(_cross_encoder_model_name, max_length=512)
                logger.warning(
                    "Cross-encoder loaded with `kernels` neutralised "
                    "(transformers/kernels import incompatibility: %s)", e,
                )
            except Exception as e2:  # noqa: BLE001
                logger.error("Cross-encoder unavailable even with repair: %s", e2)
    return _cross_encoder


@dataclass
class EnhancedSearchResult:
    """Result from enhanced hybrid search with all scoring components"""

    document_id: str
    final_score: float
    vector_score: float
    bm25_score: float
    hybrid_score: float
    importance_boost: float = 1.0
    recency_boost: float = 1.0
    graph_boost: float = 1.0  # Graph centrality boost
    cross_encoder_score: float | None = None
    llm_score: float | None = None
    document_data: dict | None = None
    content_preview: str | None = None
    connection_count: int = 0  # Number of graph connections
    is_lexical_entry: bool = False  # injected BM25-only chain-entry candidate (protected from pool cap)
    is_association: bool = False  # reached via the dedicated BM25-seeded association channel
    is_expansion: bool = False  # reached via typed-edge expansion / spine pull (NOT query relevance)
    source_edge: str | None = None  # typed synapse that surfaced this node (e.g. CAUSED_BY, RESOLVED_BY)
    association_seed: str | None = None  # BM25 seed memory this node was reached from
    association_hops: int = 0  # causal hops from the seed (1 = direct neighbor)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization"""
        return {
            "document_id": self.document_id,
            "final_score": round(self.final_score, 4),
            "vector_score": round(self.vector_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "hybrid_score": round(self.hybrid_score, 4),
            "importance_boost": round(self.importance_boost, 4),
            "recency_boost": round(self.recency_boost, 4),
            "graph_boost": round(self.graph_boost, 4),
            "cross_encoder_score": round(self.cross_encoder_score, 4) if self.cross_encoder_score else None,
            "llm_score": round(self.llm_score, 4) if self.llm_score else None,
            "content_preview": self.content_preview,
            "connection_count": self.connection_count,
            "is_lexical_entry": self.is_lexical_entry,
            "is_association": self.is_association,
            "source_edge": self.source_edge,
            "association_seed": self.association_seed,
            "association_hops": self.association_hops,
        }


@dataclass
class SearchConfig:
    """Configuration for enhanced search"""

    # Weights for fusion
    vector_weight: float = 0.6
    bm25_weight: float = 0.4

    # Boost factors
    enable_importance_boost: bool = True
    enable_recency_boost: bool = True
    importance_factor: float = 0.5  # How much importance affects score (0-1)
    recency_decay_days: float = 365.0  # Days for full decay
    recency_factor: float = 0.2  # How much recency affects score (0-1)

    # Graph-aware boost (uses connection count as centrality proxy)
    enable_graph_boost: bool = True  # Boost well-connected nodes
    graph_boost_factor: float = 0.15  # How much graph centrality affects score (0-1)
    graph_boost_log_base: float = 10.0  # Log base for connection count scaling

    # Re-ranking options
    enable_cross_encoder: bool = True
    cross_encoder_top_k: int = 20  # Re-rank top K results
    cross_encoder_barrier: bool = False  # env-gated (ENGRAM_CE_BARRIER): CE may reorder only
    # contiguous runs of query-relevance candidates; traversal-reached items (association,
    # lexical entry, expansion/spine pull) are barriers and keep their positions exactly.
    # CAUTION: a pretrained ms-marco CE scores keyword-digest queries as uniformly
    # irrelevant, so its permutation can be noise that displaces a better score order.
    # Measure on your own evalset before enabling.

    # Query-term coverage ordering (env-gated, ENGRAM_COVERAGE_BARRIER; default OFF).
    # IDF-weighted fraction of the query's terms present in the candidate, IDF taken
    # from the candidate set itself (no corpus stats needed). Applied ONLY inside
    # contiguous runs of relevance-origin candidates, so traversal-reached items
    # cannot be displaced — the same barrier invariant as the cross-encoder path.
    coverage_barrier: bool = False
    # Demote ingested noise types (document_chunk / session_meta) below real memories.
    type_prior: bool = False

    # Association tuning (env: ENGRAM_RETRIEVAL_POOL_K, ENGRAM_GRAPH_BOOST_DISTINCT).
    # retrieval_pool_k widens the Stage-4 survivor slice: when golds are absent
    # from the capped pool, the problem is candidate generation, not ranking.
    # graph_boost_distinct counts DISTINCT neighbors for centrality instead of
    # raw edge multiplicity — duplicate edges from re-ingestion otherwise
    # dominate any count(r)-based boost.
    retrieval_pool_k: int = 0
    graph_boost_distinct: bool = False  # env-gated (ENGRAM_GRAPH_BOOST_DISTINCT); cortex preset=true

    # Lexical entry (env: ENGRAM_LEXICAL_ENTRY — default OFF).
    # bm25_entry_topn injects the top-N BM25-only hits as extra candidates
    # BEFORE the fusion/boost stages. BM25 alone often surfaces the chain-entry
    # node that the vector-dominant hybrid pool misses; this gives the lexical
    # side a direct path into the candidate set so traversal can reach gold.
    bm25_entry_topn: int = 0  # env-gated (ENGRAM_LEXICAL_ENTRY); cortex preset=10
    # ENGRAM_LEXICAL_ENTRY_PROTECT (default OFF): guarantee injected lexical-entry
    # candidates survive the Stage-4 pool cap AND sit among the expansion parents,
    # so the chain entry node reaches traversal regardless of pool size. Fixes the
    # cap-drop bug where the injected entry (modest hybrid_score) was sorted below
    # hybrid hits and cut before expansion. Robust alternative to widening pool_k.
    bm25_entry_protect: bool = False  # env-gated (ENGRAM_LEXICAL_ENTRY_PROTECT); cortex preset=true
    # ENGRAM_ASSOCIATION_CHANNEL (default OFF): dedicated association retrieval.
    # Seed expansion from PURE BM25 top-N (the lexical chain entry), rank reached
    # nodes by seed_BM25 x decay^hop INDEPENDENT of the vector-dominant hybrid
    # fusion, and RESERVE final-top-k slots for them.
    association_channel: bool = False  # env-gated; enabled by ENGRAM_CORTEX_PRESET
    association_slots: int = 5  # reserved final-top-k slots for association results

    enable_llm_rerank: bool = False  # Disabled by default (expensive)
    llm_rerank_top_k: int = 10  # Re-rank top K with LLM
    llm_rerank_threshold: float = 0.7  # Only LLM rerank if importance >= threshold

    # Typed-synapse read path (ALL default OFF so unset env changes nothing).
    # Env names: ENGRAM_EDGE_EXPANSION, ENGRAM_QUARANTINE_FILTER,
    # ENGRAM_SUPERSEDE_PRECEDENCE.
    enable_edge_expansion: bool = False  # env-gated (ENGRAM_EDGE_EXPANSION); cortex preset=true
    edge_expansion_topn: int = 10  # expand typed edges from top N candidates
    edge_expansion_factor: float = 0.75  # neighbor score = factor * parent score
    # ENGRAM_EDGE_EXPANSION_BOOST (default 1.0 = legacy): multiply expanded
    # association results' final_score so causally-reached nodes compete with
    # importance-boosted hybrid hits. Multi-hop gold often lands just below the
    # top-k because boosted hybrid parents + their 1-hop neighbours occupy the
    # top slots; a modest boost surfaces the chain.
    edge_expansion_boost: float = 1.0
    edge_hops: int = 1  # ENGRAM_EDGE_HOPS: 2 = two-hop typed traversal (decay^2); cortex preset=2
    enable_spine_pull: bool = False  # ENGRAM_SPINE_PULL: include CONSOLIDATED_INTO; cortex preset=true
    enable_quarantine_filter: bool = False  # drop quarantined=true candidates pre-ranking
    enable_supersede_precedence: bool = False  # env-gated; cortex preset=true
    supersede_penalty: float = 0.4  # score multiplier for a superseded node in results

    # Shelf addressability: ENGRAM_DML_SHELF filters search results to a
    # single shelf code (nodes carrying a matching dml_code property).
    # Default None = no filtering (all shelves).
    shelf_filter: str | None = None  # env-gated (ENGRAM_DML_SHELF)

    # Offline learning loop — usage heat + bi-temporal validity.
    # ENGRAM_LEARNING_HEAT (default OFF): when ON, search() increments usage_heat
    # on recalled nodes and records traversed edges. The consolidation job
    # (offline) updates heat, invalidates superseded nodes, and reweights edges.
    # Marker-scoped writes (edu_job='cortex_learning') for reversibility.
    enable_learning_heat: bool = False  # env-gated (ENGRAM_LEARNING_HEAT)
    edge_plasticity: bool = False  # env-gated (ENGRAM_EDGE_PLASTICITY): association scoring reads edge plastic_weight
    learning_heat_increment: float = 1.0  # heat increment per recall
    learning_heat_decay_days: float = 30.0  # decay half-life for effective heat

    def __post_init__(self) -> None:
        import os

        def _on(name: str) -> bool:
            return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")

        if _on("ENGRAM_EDGE_EXPANSION"):
            self.enable_edge_expansion = True
        if _on("ENGRAM_QUARANTINE_FILTER"):
            self.enable_quarantine_filter = True
        if _on("ENGRAM_SUPERSEDE_PRECEDENCE"):
            self.enable_supersede_precedence = True
        if _on("ENGRAM_SPINE_PULL"):
            self.enable_spine_pull = True
        if _on("ENGRAM_LEARNING_HEAT"):
            self.enable_learning_heat = True
        if _on("ENGRAM_EDGE_PLASTICITY"):
            self.edge_plasticity = True
        hops = os.getenv("ENGRAM_EDGE_HOPS", "").strip()
        if hops.isdigit():
            self.edge_hops = max(1, min(3, int(hops)))
        boost = os.getenv("ENGRAM_EDGE_EXPANSION_BOOST", "").strip()
        try:
            if boost:
                self.edge_expansion_boost = max(0.0, float(boost))
        except ValueError:
            pass
        pool = os.getenv("ENGRAM_RETRIEVAL_POOL_K", "").strip()
        if pool.isdigit():
            self.retrieval_pool_k = int(pool)
        entry = os.getenv("ENGRAM_LEXICAL_ENTRY", "").strip()
        if entry.isdigit():
            self.bm25_entry_topn = max(0, int(entry))
        if _on("ENGRAM_LEXICAL_ENTRY_PROTECT"):
            self.bm25_entry_protect = True
        if _on("ENGRAM_ASSOCIATION_CHANNEL"):
            self.association_channel = True
        aslots = os.getenv("ENGRAM_ASSOCIATION_SLOTS", "").strip()
        if aslots.isdigit():
            self.association_slots = max(0, int(aslots))
        if _on("ENGRAM_GRAPH_BOOST_DISTINCT"):
            self.graph_boost_distinct = True
        if _on("ENGRAM_CE_BARRIER"):
            self.cross_encoder_barrier = True
        if _on("ENGRAM_COVERAGE_BARRIER"):
            self.coverage_barrier = True
        # ENGRAM_TYPE_PRIOR: permissive parse — anything except an explicit
        # off value enables (env values must be strings for stdio MCP spawns).
        _tp = os.getenv("ENGRAM_TYPE_PRIOR", "").strip().lower()
        if _tp and _tp not in ("0", "false", "no", "off", "disabled"):
            self.type_prior = True
        shelf = os.getenv("ENGRAM_DML_SHELF", "").strip()
        if shelf:
            self.shelf_filter = shelf
        # ENGRAM_CORTEX_PRESET: the graduated association feature set in one
        # switch — lexical entry + protection, dedicated association channel,
        # two-hop typed-edge expansion with spine pull, quarantine filter,
        # supersede precedence, distinct-neighbor centrality. Individual env
        # vars above still override/extend it.
        if _on("ENGRAM_CORTEX_PRESET"):
            self.bm25_entry_topn = self.bm25_entry_topn or 10
            self.bm25_entry_protect = True
            self.association_channel = True
            self.enable_edge_expansion = True
            self.edge_hops = max(self.edge_hops, 2)
            self.enable_spine_pull = True
            self.enable_quarantine_filter = True
            self.enable_supersede_precedence = True
            self.graph_boost_distinct = True


class EnhancedHybridSearchEngine:
    """
    Enhanced hybrid search engine with multi-stage retrieval and re-ranking.

    Architecture:
    1. Stage 1: Hybrid retrieval (vector + BM25 fusion)
    2. Stage 2: Boost application (importance + recency)
    3. Stage 3: Cross-encoder re-ranking (optional)
    4. Stage 4: LLM re-ranking (optional, for high-value queries)
    """

    # Domain configurations — env-driven. The open-source core ships one
    # domain ("memory"); add entries here to search additional graphs.
    DOMAIN_CONFIGS = {
        "memory": {
            "uri_env": "MEMGRAPH_URI",
            "default_uri": "bolt://localhost:7687",
            "user_env": "MEMGRAPH_USER",
            "user": "memgraph",
            "password_env": "MEMGRAPH_PASSWORD",
            "password": "***",
            "node_label": "Memory",
            "id_field": "memory_id",
            "embedding_field": "neural_embedding",
            "content_field": "content",
            "preview_field": "content_preview",
            "importance_field": "importance",
            "timestamp_field": "timestamp",
        },
    }

    @classmethod
    def _domain_auth(cls, cfg: dict) -> tuple[str, str]:
        """Resolve (user, password) for a domain config from env or defaults."""
        user = os.getenv(cfg.get("user_env", ""), cfg["user"]) if cfg.get("user_env") else cfg["user"]
        password = (os.getenv(cfg.get("password_env", ""), cfg["password"])
                    if cfg.get("password_env") else cfg["password"])
        return user, password

    def __init__(
        self,
        embeddings_url: str = "http://localhost:8082",
        embedding_model: str = "qwen3-embedding",
        cache_dir: str | None = None,
        config: SearchConfig | None = None,
    ):
        """
        Initialize enhanced hybrid search engine.

        Args:
            embeddings_url: OpenAI-compatible embeddings endpoint (llama.cpp server)
            embedding_model: Model name served by the embeddings endpoint
            cache_dir: BM25 cache directory
            config: Search configuration
        """
        self.embeddings_url = embeddings_url
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir or os.getenv("ENGRAM_BM25_CACHE_DIR", ".cache/bm25_cache")
        self.config = config or SearchConfig()

        # Lazy-loaded domain engines
        self._domain_engines: dict[str, HybridSearchEngine] = {}

        logger.info(
            f"Enhanced Hybrid Search initialized: "
            f"cross_encoder={self.config.enable_cross_encoder}, "
            f"llm_rerank={self.config.enable_llm_rerank}, "
            f"importance_boost={self.config.enable_importance_boost}, "
            f"recency_boost={self.config.enable_recency_boost}"
        )

    def _get_domain_engine(self, domain: str) -> HybridSearchEngine:
        """Get or create hybrid search engine for domain"""
        if domain not in self._domain_engines:
            if domain not in self.DOMAIN_CONFIGS:
                raise ValueError(f"Unknown domain: {domain}")

            cfg = self.DOMAIN_CONFIGS[domain]
            uri = os.getenv(cfg["uri_env"], cfg["default_uri"])
            user, password = self._domain_auth(cfg)

            self._domain_engines[domain] = HybridSearchEngine(
                neo4j_uri=uri,
                neo4j_user=user,
                neo4j_password=password,
                embeddings_url=self.embeddings_url,
                embedding_model=self.embedding_model,
                vector_weight=self.config.vector_weight,
                bm25_weight=self.config.bm25_weight,
                cache_dir=self.cache_dir,
            )
            logger.info(f"Created hybrid search engine for domain: {domain}")

        return self._domain_engines[domain]

    def search(
        self,
        query: str,
        domain: str = "memory",
        top_k: int = 10,
        config_override: SearchConfig | None = None,
        filters: dict | None = None,
    ) -> list[EnhancedSearchResult]:
        """
        Perform enhanced hybrid search with multi-stage retrieval.

        Args:
            query: Search query string
            domain: graph domain name (default 'memory')
            top_k: Number of final results to return
            config_override: Override default search configuration
            filters: Domain-specific filters

        Returns:
            List of EnhancedSearchResult objects
        """
        cfg = config_override or self.config

        logger.info(f"Enhanced search: query='{query[:50]}...', domain={domain}, top_k={top_k}")

        # Stage 1: Hybrid retrieval (get more than needed for re-ranking)
        retrieve_k = max(top_k * 3, cfg.cross_encoder_top_k) if cfg.enable_cross_encoder else top_k * 2

        engine = self._get_domain_engine(domain)
        hybrid_results = engine.search(query=query, domain=domain, top_k=retrieve_k, filters=filters)

        if not hybrid_results:
            logger.warning(f"No results from hybrid search for query: {query[:50]}")
            return []

        # Convert to enhanced results
        results = self._convert_to_enhanced(hybrid_results, domain)

        # Stage 1b (education read-path spike; all gated, default off)
        if cfg.enable_quarantine_filter:
            results = [r for r in results if not (r.document_data or {}).get("quarantined")]
        if cfg.enable_supersede_precedence:
            results = self._apply_supersede_precedence(results, domain, cfg)
        # Phase 2 (G-Shelf): DML shelf filter — drop results outside the
        # requested decimal shelf. Applied before boosts so the shelf scope
        # constrains the entire downstream pipeline.
        if cfg.shelf_filter:
            results = [r for r in results
                       if (r.document_data or {}).get("dml_code") == cfg.shelf_filter]

        # Stage 1c (env: ENGRAM_LEXICAL_ENTRY, default OFF). Inject top-N
        # BM25-only hits as extra candidates so the lexical chain-entry node
        # is present for traversal — the lexical side gets a direct path into
        # the candidate set before boosts/reranking/expansion.
        if cfg.bm25_entry_topn > 0:
            results = self._inject_lexical_entry(results, query, domain, cfg)

        # Stage 2: Apply importance and recency boosts
        if cfg.enable_importance_boost or cfg.enable_recency_boost:
            results = self._apply_boosts(results, domain, cfg)

        # Stage 3: Graph-aware boost (connection centrality)
        if cfg.enable_graph_boost and len(results) > 0:
            results = self._apply_graph_boost(results, domain, cfg)

        # Stage 4: Cross-encoder re-ranking
        if cfg.enable_cross_encoder and len(results) > 0:
            # Selection vs ordering: when traversal features are on, SELECT
            # the re-rank pool in fusion order (hybrid_score) so appended
            # pull/expand candidates compete positionally, while final
            # ordering stays boost-driven. Selecting by boosted score makes
            # uncalibrated importance decisive for WHICH candidates survive.
            if (cfg.enable_edge_expansion or cfg.enable_supersede_precedence
                    or cfg.enable_quarantine_filter):
                results.sort(key=lambda x: x.hybrid_score, reverse=True)
            # ENGRAM_RETRIEVAL_POOL_K: widen the survivor slice — the top_k
            # contract at the final return stays authoritative, so a larger
            # pool changes WHICH candidates survive without changing the
            # result-list size.
            pool_k = max(cfg.cross_encoder_top_k, cfg.retrieval_pool_k) \
                if cfg.retrieval_pool_k else cfg.cross_encoder_top_k
            if cfg.cross_encoder_barrier:
                # ENGRAM_CE_BARRIER: score ONLY candidates that arrived by query
                # relevance, and never rewrite final_score. The permutation is
                # applied at the final sort; traversal-reached items keep their
                # absolute positions.
                pool = sorted(results, key=lambda x: x.final_score, reverse=True)[:pool_k]
                targets = [r for r in pool if self._is_relevance_origin(r)]
                if targets:
                    self._cross_encoder_rerank(query, targets, domain, blend=False)
            elif cfg.bm25_entry_protect:
                # ENGRAM_LEXICAL_ENTRY_PROTECT: guarantee injected lexical-entry
                # candidates survive the pool cap AND sit at the front of the
                # survivor list so they are expansion parents. The chain entry
                # node thus reaches traversal regardless of pool size.
                survivors = self._lexical_protected_slice(results, pool_k)
                results = self._cross_encoder_rerank(query, survivors, domain)
            else:
                results = self._cross_encoder_rerank(query, results[:pool_k], domain)

        # Stage 4.5: typed-edge expansion (default off; ENGRAM_EDGE_EXPANSION)
        if cfg.enable_edge_expansion and results:
            results = self._apply_edge_expansion(results, domain, cfg)

        # Stage 5: LLM re-ranking (for high-importance queries)
        if cfg.enable_llm_rerank and len(results) > 0:
            # Check if query seems high-value (you could customize this logic)
            results = self._llm_rerank(query, results[: cfg.llm_rerank_top_k], domain)

        # Sort by final score and return top-k
        results.sort(key=lambda x: x.final_score, reverse=True)
        if cfg.cross_encoder_barrier:
            # CE permutes only contiguous runs of relevance-origin candidates;
            # traversal-reached items are barriers and cannot be crossed, so their
            # absolute positions are preserved (see _apply_ce_barrier_order).
            results = self._apply_ce_barrier_order(results)
        if cfg.type_prior and results:
            # Stable partition: ingested-document noise sinks below curated memories.
            results = ([r for r in results if not self._is_noise_type(r)]
                       + [r for r in results if self._is_noise_type(r)])
        if cfg.coverage_barrier and results:
            # Query-term coverage may reorder only inside relevance-origin runs, so
            # traversal-carried results keep their exact positions.
            cov = self._coverage_scores(query, results)
            results = self._apply_barrier_order(results, lambda r: cov.get(r.document_id))
        if cfg.association_channel:
            # Dedicated association channel: reserve final-top-k slots for the
            # BM25-seeded causal chain (ranked independently of hybrid fusion), so
            # the 2-hop gold is guaranteed present rather than buried by boosted
            # hybrid hits. Fill remaining slots with the best other results.
            assoc = self._association_results(query, domain, cfg)
            assoc.sort(key=lambda x: x.final_score, reverse=True)
            reserved = assoc[: cfg.association_slots]
            reserved_ids = {r.document_id for r in reserved}
            fill = [r for r in results if r.document_id not in reserved_ids]
            combined = reserved + fill[: max(0, top_k - len(reserved))]
            final_results = combined[:top_k]
        else:
            final_results = results[:top_k]

        # Phase 4 (G-Learning): Record learning signals on recalled nodes + edges
        self._record_learning_signals(final_results, domain, cfg)

        return final_results

    def _record_learning_signals(
        self,
        results: list[EnhancedSearchResult],
        domain: str,
        cfg: SearchConfig,
    ) -> None:
        """Record learning signals on recalled nodes and traversed edges.

        Called at the end of search() when enable_learning_heat is ON.
        Increments usage_heat on returned nodes, records edge traversals for
        confidence reweighting, and applies bi-temporal filtering to demote
        invalid (superseded) nodes.

        Args:
            results: Final search results (after all ranking stages)
            domain: Domain name
            cfg: Search config (checks enable_learning_heat)
        """
        if not cfg.enable_learning_heat:
            return

        try:
            from ..eval.consolidation_job import ConsolidationJob

            self._get_domain_engine(domain)
            # Extract URI from env (the driver object doesn't expose it cleanly)
            domain_cfg = self.DOMAIN_CONFIGS[domain]
            uri = os.getenv(domain_cfg["uri_env"], domain_cfg["default_uri"])
            user, password = self._domain_auth(domain_cfg)
            job = ConsolidationJob(uri, user, password)

            # 1. Increment usage_heat on recalled nodes
            memory_ids = [r.document_id for r in results if r.document_id]
            if memory_ids:
                job.increment_usage_heat(memory_ids, cfg.learning_heat_increment)

            # 2. Record edge traversals for association results
            for r in results:
                if r.is_association and r.source_edge and r.association_seed:
                    job.record_edge_traversal(
                        r.source_edge,
                        r.association_seed,
                        r.document_id,
                    )

            # 3. Bi-temporal filter: demote invalid nodes
            if memory_ids:
                validity = job.apply_bitemporal_filter(memory_ids)
                for r in results:
                    if r.document_id in validity["invalid"]:
                        # Demote invalid nodes (score multiplier 0.3)
                        r.final_score *= 0.3

            job.close()

        except Exception as e:  # noqa: BLE001
            logger.warning(f"Learning signals recording failed: {e}")

    def _convert_to_enhanced(self, hybrid_results: list[HybridSearchResult], domain: str) -> list[EnhancedSearchResult]:
        """Convert HybridSearchResult to EnhancedSearchResult"""
        cfg = self.DOMAIN_CONFIGS[domain]

        # Batch-fetch document data for BM25-only results (missing document_data)
        missing_ids = [hr.document_id for hr in hybrid_results if not hr.document_data]
        fetched_data = {}
        if missing_ids:
            fetched_data = self._batch_fetch_documents(missing_ids, domain)

        results = []
        for hr in hybrid_results:
            data = hr.document_data or fetched_data.get(hr.document_id, {})

            # Extract content preview
            preview = data.get(cfg["preview_field"]) or data.get(cfg["content_field"], "")
            if preview and len(preview) > 200:
                preview = preview[:200] + "..."

            results.append(
                EnhancedSearchResult(
                    document_id=hr.document_id,
                    final_score=hr.hybrid_score,  # Initial score
                    vector_score=hr.vector_score,
                    bm25_score=hr.bm25_score,
                    hybrid_score=hr.hybrid_score,
                    document_data=data,
                    content_preview=preview,
                )
            )

        return results

    @staticmethod
    def _lexical_protected_slice(results: list, pool_k: int) -> list:
        """Guarantee injected lexical-entry candidates survive the pool cap and
        lead the survivor list (so they are expansion parents). Non-lexical
        candidates fill the remaining pool slots in their existing (hybrid_score)
        order. Robust alternative to widening pool_k for the chain-entry seed."""
        lexical = [r for r in results if getattr(r, "is_lexical_entry", False)]
        others = [r for r in results if not getattr(r, "is_lexical_entry", False)]
        return lexical + others[: max(0, pool_k - len(lexical))]

    def _association_results(self, query: str, domain: str, cfg: SearchConfig) -> list:
        """Dedicated association channel (ENGRAM_ASSOCIATION_CHANNEL). Seed expansion
        from PURE BM25 top-N (the lexical chain entry), walk typed causal edges up
        to edge_hops, and score each reached node by seed_BM25 x decay^hop —
        INDEPENDENT of the vector-dominant hybrid fusion/boosts. With
        edge_plasticity on, each hop also multiplies by the edge's plastic_weight
        (clamped to [0.3, 2.0]). Returns association results for reserved slots."""
        engine = self._get_domain_engine(domain)
        id_field = self.DOMAIN_CONFIGS[domain]["id_field"]
        node_label = self.DOMAIN_CONFIGS[domain]["node_label"]
        try:
            bm25 = engine._bm25_search(query, domain, cfg.bm25_entry_topn or 10)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"association-channel BM25 search failed: {e}")
            return []
        if not bm25:
            return []
        rels = ["CAUSED_BY", "CAUSED", "RESOLVED_BY", "SUPERSEDES"]
        if cfg.enable_spine_pull:
            rels.append("CONSOLIDATED_INTO")
        seeds = dict(bm25)
        decay = cfg.edge_expansion_factor
        # provenance per reached node: score, originating BM25 seed, hop count, last edge type
        best: dict[str, dict] = {}
        frontier = {nid: {"score": sc, "seed": nid, "hops": 0} for nid, sc in seeds.items()}
        try:
            with engine.driver.session() as session:
                for hop in range(1, max(1, cfg.edge_hops) + 1):
                    if not frontier:
                        break
                    rows = list(session.run(
                        f"MATCH (c:{node_label})-[r]-(n:{node_label}) "
                        f"WHERE c.{id_field} IN $ids AND type(r) IN $rels "
                        f"AND coalesce(n.quarantined, false) = false "
                        f"RETURN c.{id_field} AS cid, n.{id_field} AS nid, type(r) AS rel, "
                        f"coalesce(r.plastic_weight, 1.0) AS w",
                        ids=list(frontier.keys()), rels=rels))
                    nxt: dict[str, dict] = {}
                    for row in rows:
                        nid, cid, rel = row["nid"], row["cid"], row["rel"]
                        if not nid or nid in seeds:
                            continue
                        base = frontier.get(cid)
                        if base is None:
                            continue
                        sc = float(base["score"]) * decay
                        if cfg.edge_plasticity:
                            sc *= max(0.3, min(2.0, float(row.get("w", 1.0))))
                        prov = {"score": sc, "seed": str(base["seed"]), "hops": int(base["hops"]) + 1, "rel": rel}
                        if sc > float(nxt.get(nid, {}).get("score", 0.0)):
                            nxt[nid] = prov
                        if sc > float(best.get(nid, {}).get("score", 0.0)):
                            best[nid] = prov
                    frontier = dict(sorted(nxt.items(), key=lambda x: -float(x[1]["score"]))[: cfg.edge_expansion_topn])
        except Exception as e:  # noqa: BLE001
            logger.warning(f"association-channel expansion skipped: {e}")
            return []
        if not best:
            return []
        nodes = self._batch_fetch_documents(list(best.keys()), domain)
        out = []
        for nid, prov in best.items():
            out.append(EnhancedSearchResult(
                document_id=nid, final_score=prov["score"], vector_score=0.0,
                bm25_score=0.0, hybrid_score=prov["score"],
                document_data=nodes.get(nid, {}), is_association=True,
                source_edge=prov["rel"], association_seed=prov["seed"],
                association_hops=prov["hops"],
            ))
        return out

    def _inject_lexical_entry(
        self, results: list[EnhancedSearchResult], query: str, domain: str, cfg: SearchConfig
    ) -> list[EnhancedSearchResult]:
        """Inject top-N BM25-only hits as extra candidates so the chain entry
        node (hop_from) is present for traversal.

        Runs a pure BM25 query and injects the top-N hits (deduped against the
        existing hybrid results) so they compete in the subsequent boost/rerank
        stages and become available for edge expansion to reach gold.

        Returns the augmented result list (original results + injected).
        """
        engine = self._get_domain_engine(domain)
        id_field = self.DOMAIN_CONFIGS[domain]["id_field"]
        try:
            bm25_results = engine._bm25_search(query, domain, cfg.bm25_entry_topn)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"lexical-entry BM25 search failed: {e}")
            return results
        if not bm25_results:
            return results

        existing_ids = {r.document_id for r in results}
        injected = []
        for doc_id, bm25_score in bm25_results.items():
            if doc_id in existing_ids:
                continue
            # Fetch document data for this BM25-only hit
            try:
                node_data = self._batch_fetch_documents([doc_id], domain).get(doc_id, {})
            except Exception:  # noqa: BLE001
                node_data = {}
            # BM25-only candidates enter with a modest hybrid_score so they
            # compete fairly in the subsequent stages (boosts, rerank, expansion).
            # The bm25_score itself is a TF-IDF cosine in [0,1]; we use it
            # directly as the hybrid_score for lexical-entry candidates.
            injected.append(EnhancedSearchResult(
                document_id=doc_id,
                final_score=bm25_score * 0.8,  # slight penalty vs hybrid hits
                vector_score=0.0,
                bm25_score=bm25_score,
                hybrid_score=bm25_score * 0.8,
                document_data=node_data,
                is_lexical_entry=True,
            ))
        if injected:
            logger.debug(f"lexical-entry injected {len(injected)} BM25-only candidates")
            results.extend(injected)
        return results

    def _apply_supersede_precedence(
        self, results: list[EnhancedSearchResult], domain: str, cfg: SearchConfig
    ) -> list[EnhancedSearchResult]:
        """A superseded node loses to its successor: demote nodes that a
        result supersedes, and pull in successors of returned nodes (the
        CURRENT record for a stale match) — the recency-of-truth rule."""
        ids = [r.document_id for r in results if r.document_id]
        if not ids:
            return results
        engine = self._get_domain_engine(domain)
        id_field = self.DOMAIN_CONFIGS[domain]["id_field"]
        try:
            with engine.driver.session() as session:
                inside = list(session.run(
                    f"MATCH (a:Memory)-[r:SUPERSEDES]->(b:Memory) "
                    f"WHERE a.{id_field} IN $ids AND b.{id_field} IN $ids "
                    f"RETURN a.{id_field} AS newer, b.{id_field} AS older", ids=ids))
                pulls = list(session.run(
                    f"MATCH (x:Memory)-[r:SUPERSEDES]->(b:Memory) "
                    f"WHERE b.{id_field} IN $ids AND NOT x.{id_field} IN $ids "
                    f"AND coalesce(x.quarantined, false) = false "
                    f"RETURN b.{id_field} AS older, x.{id_field} AS newer, x AS node", ids=ids))
        except Exception as e:  # noqa: BLE001 - precedence is an enhancement, never fatal
            logger.warning(f"supersede precedence skipped: {e}")
            return results
        demote = {(r["newer"], r["older"]) for r in inside}
        for r in results:
            for newer, older in demote:
                if r.document_id == older:
                    r.final_score *= cfg.supersede_penalty
        by_id = {r.document_id: r for r in results if r.document_id}
        for p in pulls:
            host = by_id.get(p["older"])
            if not host or p["newer"] in by_id:
                continue
            results.append(EnhancedSearchResult(
                document_id=p["newer"],
                final_score=host.final_score * 1.05,
                vector_score=0.0, bm25_score=0.0, hybrid_score=host.hybrid_score * 1.05,
                document_data=dict(p["node"]),
                is_expansion=True, source_edge="CONSOLIDATED_INTO", association_hops=1,
            ))
        return results

    def _apply_edge_expansion(
        self, results: list[EnhancedSearchResult], domain: str, cfg: SearchConfig
    ) -> list[EnhancedSearchResult]:
        """Fuse typed-edge neighbours of top candidates into the result set:
        recalling a failure surfaces its fix, and vice versa. With
        cfg.edge_hops=2 the traversal continues one hop deeper at factor^2
        (multi-hop chains: failure -> fix -> what-it-unblocked)."""
        parents = [r for r in results[: cfg.edge_expansion_topn] if r.document_id]
        if not parents:
            return results
        rels = ["CAUSED_BY", "RESOLVED_BY", "SUPERSEDES"]
        if cfg.enable_spine_pull:
            rels.append("CONSOLIDATED_INTO")
        # ENGRAM_FULL_CAUSAL=true adds the remaining causal+pathway edge
        # types to the traversal (default off = the core causal set).
        if os.getenv("ENGRAM_FULL_CAUSAL", "").strip().lower() in ("1", "true", "yes"):
            for extra in ("CAUSED", "SOLUTION_CHAIN", "NARRATIVE_PATHWAY", "EVOLVED_FROM"):
                if extra not in rels:
                    rels.append(extra)
        engine = self._get_domain_engine(domain)
        id_field = self.DOMAIN_CONFIGS[domain]["id_field"]
        pscore = {r.document_id: (r.final_score, r.hybrid_score) for r in parents}
        best: dict[str, tuple[float, float, dict, int]] = {}
        frontier = list(pscore.keys())
        try:
            with engine.driver.session() as session:
                for hop in range(1, max(1, cfg.edge_hops) + 1):
                    if not frontier:
                        break
                    rows = list(session.run(
                        f"MATCH (c:Memory)-[r]-(n:Memory) "
                        f"WHERE c.{id_field} IN $ids AND type(r) IN $rels "
                        f"AND coalesce(n.quarantined, false) = false "
                        f"RETURN c.{id_field} AS cid, n.{id_field} AS nid, "
                        f"n AS node, r.confidence AS conf",
                        ids=frontier, rels=rels))
                    for row in rows:
                        nid = row["nid"]
                        if not nid or nid in pscore:
                            continue
                        cid = row["cid"]
                        if cid in pscore:
                            base_f, base_h, o = pscore[cid][0], pscore[cid][1], cid
                        elif cid in best:
                            base_f, base_h, o = best[cid][0], best[cid][1], best[cid][3]
                        else:
                            continue
                        # base_f is the parent's ALREADY-decayed score, so each
                        # hop applies exactly one factor step (origin score *
                        # factor^h overall), times edge confidence past hop 1.
                        decay = cfg.edge_expansion_factor
                        conf = row["conf"] if "conf" in row else 1.0
                        conf = float(conf) if conf else 1.0
                        s = base_f * decay * (conf if hop > 1 else 1.0)
                        if s > best.get(nid, (0.0, 0.0, {}, ""))[0]:
                            best[nid] = (s, base_h * decay, dict(row["node"]), o)
                    # frontier for next hop: best-scoring nodes added this hop
                    frontier = [nid for nid, _ in sorted(
                        ((n, b[0]) for n, b in best.items()),
                        key=lambda t: -t[1])[: cfg.edge_expansion_topn]]
        except Exception as e:  # noqa: BLE001
            logger.warning(f"edge expansion skipped: {e}")
            return results
        for nid, (score, hyb, node, _o) in best.items():
            results.append(EnhancedSearchResult(
                document_id=nid, final_score=score * getattr(cfg, "edge_expansion_boost", 1.0),
                vector_score=0.0, bm25_score=0.0, hybrid_score=hyb,
                document_data=node,
                is_expansion=True, source_edge=str(_o) if _o else None,
            ))
        return results

    def _batch_fetch_documents(self, doc_ids: list[str], domain: str) -> dict[str, dict]:
        """Fetch document data from DB for results missing document_data (BM25-only hits)."""
        if not doc_ids:
            return {}

        cfg = self.DOMAIN_CONFIGS[domain]
        engine = self._get_domain_engine(domain)

        try:
            query = f"""
                MATCH (d:{cfg["node_label"]})
                WHERE d.{cfg["id_field"]} IN $doc_ids
                RETURN d.{cfg["id_field"]} as id, d as document
            """
            with engine.driver.session() as session:
                result = session.run(query, doc_ids=doc_ids)
                return {record["id"]: dict(record["document"]) for record in result}
        except Exception as e:
            logger.warning(f"Batch fetch for BM25-only results failed: {e}")
            return {}

    def _apply_boosts(
        self, results: list[EnhancedSearchResult], domain: str, cfg: SearchConfig
    ) -> list[EnhancedSearchResult]:
        """Apply importance and recency boosts"""
        domain_cfg = self.DOMAIN_CONFIGS[domain]
        now = datetime.now()

        for r in results:
            data = r.document_data or {}

            # Importance boost
            if cfg.enable_importance_boost:
                importance = data.get(domain_cfg["importance_field"], 0.5)
                if importance is None:
                    importance = 0.5
                # Scale: importance 0 -> 0.5 boost, importance 1 -> 1.0 boost
                r.importance_boost = (1 - cfg.importance_factor) + (importance * cfg.importance_factor)

            # Recency boost
            if cfg.enable_recency_boost:
                timestamp = data.get(domain_cfg["timestamp_field"])
                if timestamp:
                    try:
                        # Handle various timestamp formats
                        if isinstance(timestamp, str):
                            ts_str = timestamp[:19].replace("T", " ")
                            ts_date = datetime.fromisoformat(ts_str)
                        elif hasattr(timestamp, "to_native"):
                            ts_date = timestamp.to_native()
                        else:
                            ts_date = timestamp

                        days_ago = (now - ts_date).days
                        # Linear decay: 1.0 for today, 0.0 at decay_days
                        recency_raw = max(0, 1 - (days_ago / cfg.recency_decay_days))
                        # Scale: recency 0 -> (1-factor) boost, recency 1 -> 1.0 boost
                        r.recency_boost = (1 - cfg.recency_factor) + (recency_raw * cfg.recency_factor)
                    except Exception as e:
                        logger.debug(f"Failed to parse timestamp {timestamp}: {e}")
                        r.recency_boost = 1 - (cfg.recency_factor / 2)  # Neutral

            # Update final score with boosts
            r.final_score = r.hybrid_score * r.importance_boost * r.recency_boost

        logger.debug(f"Applied boosts to {len(results)} results")
        return results

    def _apply_graph_boost(
        self, results: list[EnhancedSearchResult], domain: str, cfg: SearchConfig
    ) -> list[EnhancedSearchResult]:
        """
        Apply graph-aware boost based on node connectivity.

        Well-connected nodes (high degree centrality) get boosted because
        they're more central to the knowledge graph structure.
        """
        if not results:
            return results

        domain_cfg = self.DOMAIN_CONFIGS[domain]

        try:
            from neo4j import GraphDatabase

            # Get connection for the domain
            uri = os.environ.get(domain_cfg["uri_env"], domain_cfg["default_uri"])
            user, password = self._domain_auth(domain_cfg)
            driver = GraphDatabase.driver(uri, auth=(user, password))

            # Query connection counts for all result IDs
            id_field = domain_cfg["id_field"]
            node_label = domain_cfg["node_label"]
            doc_ids = [r.document_id for r in results]

            # Cypher query to get connection counts
            # Count all relationships (both directions). With
            # ENGRAM_GRAPH_BOOST_DISTINCT: count DISTINCT neighbors — raw
            # relationship counts are poisoned by duplicate multi-edges.
            if getattr(cfg, "graph_boost_distinct", False):
                query = f"""
                UNWIND $doc_ids AS doc_id
                MATCH (n:{node_label} {{{id_field}: doc_id}})
                OPTIONAL MATCH (n)-[]-(m)
                RETURN doc_id, count(DISTINCT id(m)) AS connection_count
                """
            else:
                query = f"""
                UNWIND $doc_ids AS doc_id
                MATCH (n:{node_label} {{{id_field}: doc_id}})
                OPTIONAL MATCH (n)-[r]-()
                RETURN doc_id, count(r) AS connection_count
                """

            with driver.session() as session:
                result = session.run(query, doc_ids=doc_ids)
                connection_counts = {row["doc_id"]: row["connection_count"] for row in result}

            driver.close()

            # Find max connections for normalization
            max_connections = max(connection_counts.values()) if connection_counts else 1
            max_connections = max(max_connections, 1)  # Avoid division by zero

            import math

            # Apply graph boost to each result
            for r in results:
                conn_count = connection_counts.get(r.document_id, 0)
                r.connection_count = conn_count

                if conn_count > 0:
                    # Log-scale boost: log(connections+1) / log(max+1)
                    # This prevents very high connection counts from dominating
                    log_base = cfg.graph_boost_log_base
                    normalized_centrality = math.log(conn_count + 1, log_base) / math.log(max_connections + 1, log_base)
                    normalized_centrality = min(1.0, normalized_centrality)

                    # Scale: centrality 0 -> (1-factor), centrality 1 -> 1.0
                    r.graph_boost = (1 - cfg.graph_boost_factor) + (normalized_centrality * cfg.graph_boost_factor)
                else:
                    # Slight penalty for isolated nodes
                    r.graph_boost = 1 - (cfg.graph_boost_factor / 2)

                # Update final score
                r.final_score = r.final_score * r.graph_boost

            logger.info(f"Applied graph boost to {len(results)} results (max_connections={max_connections})")

        except Exception as e:
            logger.warning(f"Graph boost failed, skipping: {e}")
            # Don't modify scores if graph query fails

        return results

    @staticmethod
    def _is_relevance_origin(r: EnhancedSearchResult) -> bool:
        """True when the candidate arrived by query relevance (hybrid/BM25/vector),
        i.e. it was NOT injected by traversal (association, lexical entry, expansion)."""
        return not (r.is_association or r.is_lexical_entry or r.is_expansion)

    NOISE_TYPES = frozenset({"document_chunk", "session_meta"})
    _TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")

    def _is_noise_type(self, r: EnhancedSearchResult) -> bool:
        """Ingested-document noise, not a curated memory."""
        data = r.document_data or {}
        mt = (data.get("memory_type") or data.get("legacy_memory_type") or "").lower()
        return mt in self.NOISE_TYPES

    def _coverage_scores(
        self, query: str, results: list[EnhancedSearchResult]
    ) -> dict[str, float]:
        """IDF-weighted fraction of the query's terms present in each candidate.

        IDF is computed over the candidate set itself, so no corpus-wide statistics are
        needed and the call is cheap. This is the signal that actually discriminates on
        keyword-style queries, where a pretrained cross-encoder returns uniformly
        negative scores (measured).
        """
        qterms = sorted(set(self._TOKEN_RE.findall((query or "").lower())))
        if not qterms or not results:
            return {}
        docs: dict[str, set[str]] = {}
        for r in results:
            data = r.document_data or {}
            txt = f"{data.get('title', '')} {r.content_preview or data.get('content_preview') or ''}"
            docs[r.document_id] = set(self._TOKEN_RE.findall(txt.lower()))
        n = len(docs)
        df = collections.Counter(t for d in docs.values() for t in d)
        idf = {t: math.log((n + 1.0) / (df.get(t, 0) + 0.5)) for t in qterms}
        den = sum(idf.values()) or 1.0
        return {mid: sum(idf[t] for t in qterms if t in d) / den
                for mid, d in docs.items()}

    def _apply_barrier_order(
        self, results: list[EnhancedSearchResult], key
    ) -> list[EnhancedSearchResult]:
        """Reorder ONLY inside contiguous runs of relevance-origin candidates.

        Traversal-reached items (association, lexical entry, expansion/spine pull) are
        barriers: they cannot be moved and cannot be crossed, so their absolute
        positions survive any reordering signal applied here.
        """
        out: list[EnhancedSearchResult] = []
        run: list[EnhancedSearchResult] = []

        def flush() -> None:
            if run:
                run.sort(key=lambda x: -key(x))
                out.extend(run)
                run.clear()

        for r in results:
            k = key(r)
            if self._is_relevance_origin(r) and k is not None:
                run.append(r)
            else:
                flush()
                out.append(r)
        flush()
        return out

    def _apply_ce_barrier_order(
        self, results: list[EnhancedSearchResult]
    ) -> list[EnhancedSearchResult]:
        """Permute cross-encoder scores only inside contiguous relevance runs."""
        return self._apply_barrier_order(
            results,
            lambda r: r.cross_encoder_score if r.cross_encoder_score is not None else None,
        )

    def _cross_encoder_rerank(
        self, query: str, results: list[EnhancedSearchResult], domain: str,
        blend: bool = True,
    ) -> list[EnhancedSearchResult]:
        """Re-rank results using cross-encoder.

        blend=False stores the CE score without touching final_score — required by
        the barrier mode, where ordering is applied as a permutation at the final sort
        so that traversal-carried slices keep their exact positions.
        """
        cross_encoder = get_cross_encoder()
        if cross_encoder is None:
            logger.warning("Cross-encoder not available, skipping re-ranking")
            return results

        if not results:
            return results

        # Prepare query-document pairs
        pairs = []
        for r in results:
            content = r.content_preview or ""
            if r.document_data:
                # Add title if available
                title = r.document_data.get("title", "")
                if title:
                    content = f"{title}. {content}"
            pairs.append([query, content[:512]])  # Truncate to max length

        try:
            # Get cross-encoder scores
            scores = cross_encoder.predict(pairs)

            # Update results with cross-encoder scores
            for r, score in zip(results, scores, strict=False):
                r.cross_encoder_score = float(score)
                if not blend:
                    continue
                # Combine with existing score (weighted average)
                # Cross-encoder score is usually in range [-10, 10], normalize to [0, 1]
                normalized_ce = (score + 10) / 20
                normalized_ce = max(0, min(1, normalized_ce))
                # Final score: 40% original, 60% cross-encoder (cross-encoder is more accurate)
                r.final_score = 0.4 * r.final_score + 0.6 * normalized_ce

            logger.info(f"Cross-encoder re-ranked {len(results)} results")

        except Exception as e:
            logger.error(f"Cross-encoder re-ranking failed: {e}")

        return results

    def _llm_rerank(self, query: str, results: list[EnhancedSearchResult], domain: str) -> list[EnhancedSearchResult]:
        """Re-rank using an OpenAI-compatible chat LLM for high-precision ranking"""
        if not results:
            return results

        # Build prompt for LLM ranking
        docs_text = ""
        for i, r in enumerate(results):
            content = r.content_preview or "No content"
            docs_text += f"\n[Doc {i + 1}] {content[:300]}\n"

        prompt = f"""Rate the relevance of each document to the query on a scale of 0-10.

Query: {query}

Documents:
{docs_text}

Output JSON only: {{"ratings": [score1, score2, ...]}}"""

        try:
            import os

            llama_inference_url = os.getenv("LLM_URL", "http://localhost:8080")
            llama_api_key = os.getenv("LLM_API_KEY", "")
            headers = {"Authorization": f"Bearer {llama_api_key}"} if llama_api_key else {}
            response = requests.post(
                f"{llama_inference_url}/v1/chat/completions",
                headers=headers,
                json={
                    "model": os.getenv("ENGRAM_LLM_MODEL", "local-model"),
                    "messages": [
                        {"role": "system", "content": "You are a relevance evaluator. Output only valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 200,
                },
                timeout=30,
            )

            if response.status_code == 200:
                choices = response.json().get("choices", [{}])
                content = choices[0].get("message", {}).get("content", "") if choices else ""
                # Extract JSON
                import re

                json_match = re.search(r"\{[^}]+\}", content)
                if json_match:
                    ratings_data = json.loads(json_match.group())
                    ratings = ratings_data.get("ratings", [])

                    # Apply LLM scores
                    for r, score in zip(results, ratings, strict=False):
                        if isinstance(score, (int, float)):
                            r.llm_score = score / 10.0  # Normalize to 0-1
                            # Blend: 30% original, 70% LLM (LLM is most accurate)
                            r.final_score = 0.3 * r.final_score + 0.7 * r.llm_score

                    logger.info(f"LLM re-ranked {len(results)} results")

        except Exception as e:
            logger.error(f"LLM re-ranking failed: {e}")

        return results

    def rebuild_bm25_index(self, domain: str) -> dict[str, int]:
        """Rebuild BM25 index for a domain"""
        engine = self._get_domain_engine(domain)
        engine._build_bm25_index(domain)

        stats = engine.get_statistics(domain)
        return stats.get("bm25", {})

    def rebuild_all_bm25_indexes(self) -> dict[str, dict[str, int]]:
        """Rebuild BM25 indexes for all domains"""
        results = {}
        for domain in self.DOMAIN_CONFIGS:
            try:
                results[domain] = self.rebuild_bm25_index(domain)
                logger.info(f"Rebuilt BM25 index for {domain}: {results[domain]}")
            except Exception as e:
                logger.error(f"Failed to rebuild BM25 for {domain}: {e}")
                results[domain] = {"error": str(e)}
        return results

    def get_statistics(self, domain: str) -> dict[str, Any]:
        """Get search engine statistics for a domain"""
        engine = self._get_domain_engine(domain)
        base_stats = engine.get_statistics(domain)

        return {
            **base_stats,
            "enhanced_features": {
                "cross_encoder_enabled": self.config.enable_cross_encoder,
                "cross_encoder_model": _cross_encoder_model_name if self.config.enable_cross_encoder else None,
                "llm_rerank_enabled": self.config.enable_llm_rerank,
                "importance_boost": self.config.enable_importance_boost,
                "recency_boost": self.config.enable_recency_boost,
                "recency_decay_days": self.config.recency_decay_days,
            },
        }

    def close(self):
        """Close all domain connections"""
        for domain, engine in self._domain_engines.items():
            try:
                engine.close()
            except Exception as e:
                logger.error(f"Error closing {domain} engine: {e}")
        self._domain_engines.clear()

    # ------------------------------------------------------------------ #
    # Shelf addressability (dml_code property)                             #
    # ------------------------------------------------------------------ #

    def list_shelves(self, domain: str = "memory") -> list[dict]:
        """Return the DML shelf catalog with node counts.

        Queries the graph for distinct dml_code values on non-quarantined
        nodes and returns a catalog sorted by shelf code.
        """
        engine = self._get_domain_engine(domain)
        id_field = self.DOMAIN_CONFIGS[domain]["id_field"]
        node_label = self.DOMAIN_CONFIGS[domain]["node_label"]
        try:
            with engine.driver.session() as session:
                rows = list(session.run(
                    f"MATCH (n:{node_label}) "
                    f"WHERE n.dml_code IS NOT NULL "
                    f"  AND (n.quarantined IS NULL OR n.quarantined = false) "
                    f"RETURN n.dml_code AS code, count(n) AS node_count "
                    f"ORDER BY code"
                ))
            # Load shelf labels from the classification file
            labels = self._load_shelf_labels()
            catalog = []
            for row in rows:
                code = row["code"]
                catalog.append({
                    "code": code,
                    "label": labels.get(code, f"Shelf {code}"),
                    "node_count": row["node_count"],
                })
            return catalog
        except Exception as e:
            logger.warning(f"list_shelves failed: {e}")
            return []

    def browse_shelf(self, shelf_code: str, domain: str = "memory",
                     limit: int = 20) -> list[dict]:
        """Browse nodes in a specific DML shelf.

        Returns non-quarantined nodes with the given dml_code, ordered by
        importance descending. Each result carries document_id, dml_code,
        content_preview, and importance.
        """
        engine = self._get_domain_engine(domain)
        id_field = self.DOMAIN_CONFIGS[domain]["id_field"]
        node_label = self.DOMAIN_CONFIGS[domain]["node_label"]
        content_field = self.DOMAIN_CONFIGS[domain]["content_field"]
        try:
            with engine.driver.session() as session:
                rows = list(session.run(
                    f"MATCH (n:{node_label}) "
                    f"WHERE n.dml_code = $shelf "
                    f"  AND (n.quarantined IS NULL OR n.quarantined = false) "
                    f"RETURN n.{id_field} AS document_id, "
                    f"       n.dml_code AS dml_code, "
                    f"       n.{content_field} AS content, "
                    f"       n.importance AS importance "
                    f"ORDER BY n.importance DESC "
                    f"LIMIT $limit",
                    shelf=shelf_code, limit=limit
                ))
            results = []
            for row in rows:
                content = row.get("content") or ""
                preview = content[:200] + "..." if len(content) > 200 else content
                results.append({
                    "document_id": row["document_id"],
                    "dml_code": row["dml_code"],
                    "content_preview": preview,
                    "importance": row.get("importance"),
                })
            return results
        except Exception as e:
            logger.warning(f"browse_shelf failed: {e}")
            return []

    @staticmethod
    def _load_shelf_labels() -> dict[str, str]:
        """Load shelf code -> label mapping from ENGRAM_SHELF_LABELS (JSON
        file with a top-level "classes" object). Optional; empty when unset."""
        import json
        path = os.getenv("ENGRAM_SHELF_LABELS", "")
        if path and os.path.exists(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                return data.get("classes", {})
            except Exception:
                pass
        return {}


# Convenience function for quick searches
def enhanced_search(
    query: str,
    domain: str = "memory",
    top_k: int = 10,
    enable_cross_encoder: bool = True,
    enable_llm_rerank: bool = False,
) -> list[dict]:
    """
    Convenience function for enhanced hybrid search.

    Args:
        query: Search query
        domain: graph domain name (default 'memory')
        top_k: Number of results
        enable_cross_encoder: Use cross-encoder re-ranking
        enable_llm_rerank: Use LLM re-ranking (slower but more accurate)

    Returns:
        List of result dictionaries
    """
    config = SearchConfig(enable_cross_encoder=enable_cross_encoder, enable_llm_rerank=enable_llm_rerank)

    engine = EnhancedHybridSearchEngine(config=config)
    try:
        results = engine.search(query, domain, top_k)
        return [r.to_dict() for r in results]
    finally:
        engine.close()
