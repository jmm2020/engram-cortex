"""
Hybrid Search Engine

Combines vector similarity and BM25 keyword matching for optimal retrieval.
The fusion core of engram-cortex hybrid recall.
"""

import json
import logging
import os
import pickle
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests
from neo4j import GraphDatabase

from .bm25_retrieval import BM25Retriever

logger = logging.getLogger(__name__)


@dataclass
class HybridSearchResult:
    """Result from hybrid search with combined scoring"""

    document_id: str
    hybrid_score: float
    vector_score: float
    bm25_score: float
    document_data: dict | None = None


class HybridSearchEngine:
    """
    Unified hybrid search across vector similarity and BM25 keyword matching.

    Combines two complementary retrieval strategies:
    1. Vector similarity: Semantic understanding via embeddings
    2. BM25 keyword: Exact term matching and lexical relevance

    The final ranking uses a weighted fusion of both scores.
    """

    def __init__(
        self,
        neo4j_uri: str,
        neo4j_user: str,
        neo4j_password: str,
        embeddings_url: str = "http://localhost:8082",
        embedding_model: str = "qwen3-embedding",
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        cache_dir: str | None = None,
    ):
        """
        Initialize hybrid search engine.

        Args:
            neo4j_uri: Neo4j connection URI
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
            embeddings_url: OpenAI-compatible embeddings endpoint (llama.cpp server)
            embedding_model: Embedding model name
            vector_weight: Weight for vector similarity scores (0-1)
            bm25_weight: Weight for BM25 scores (0-1)
            cache_dir: BM25 cache directory (default: ./.cache/bm25_cache)
        """
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.embeddings_url = embeddings_url
        self.embedding_model = embedding_model
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

        # BM25 cache directory for persistence (ENGRAM_BM25_CACHE_DIR lets
        # separate instances keep separate index caches)
        default_cache = os.getenv("ENGRAM_BM25_CACHE_DIR", ".cache/bm25_cache")
        self.bm25_cache_dir = Path(cache_dir if cache_dir else default_cache)
        self.bm25_cache_dir.mkdir(parents=True, exist_ok=True)

        # BM25 retrievers per domain (loaded from cache or built on-demand)
        self.bm25_retrievers: dict[str, BM25Retriever] = {}

        # BM25 delta layer (ENGRAM_BM25_DELTA, default OFF): the cached index
        # is a snapshot — nodes created after it was built are invisible to
        # keyword recall. The delta layer indexes post-watermark docs in
        # memory and merges their scores at query time.
        def _on(name: str) -> bool:
            return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")

        self.bm25_delta_enabled = _on("ENGRAM_BM25_DELTA")
        self.bm25_delta_cap = int(os.getenv("ENGRAM_BM25_DELTA_CAP", "2000"))
        self.bm25_delta_ttl = float(os.getenv("ENGRAM_BM25_DELTA_TTL", "600"))
        self._bm25_delta: dict[str, tuple[BM25Retriever | None, float]] = {}

        # Validate weights
        total_weight = vector_weight + bm25_weight
        if abs(total_weight - 1.0) > 0.01:
            logger.warning(f"Weights don't sum to 1.0 (vector={vector_weight}, bm25={bm25_weight}). Normalizing...")
            self.vector_weight = vector_weight / total_weight
            self.bm25_weight = bm25_weight / total_weight

    def search(
        self,
        query: str,
        domain: str = "memory",
        top_k: int = 10,
        rebuild_bm25_index: bool = False,
        filters: dict | None = None,
    ) -> list[HybridSearchResult]:
        """
        Perform hybrid search combining vector and BM25 scores.

        Args:
            query: Search query string
            domain: graph domain name (default 'memory')
            top_k: Number of results to return
            rebuild_bm25_index: Force rebuild of BM25 index
            filters: Optional filters (namespace, importance_threshold, etc.)

        Returns:
            Ranked list of HybridSearchResult objects
        """
        if not query.strip():
            logger.warning("Empty query provided")
            return []

        logger.info(f"Hybrid search: query='{query[:50]}...', domain={domain}, top_k={top_k}")

        # 1. Get query embedding
        query_embedding = self._get_embedding(query)
        if query_embedding is None:
            logger.error("Failed to generate query embedding, falling back to BM25 only")
            return self._bm25_only_search(query, domain, top_k, filters)

        # 2. Ensure BM25 index exists
        if domain not in self.bm25_retrievers or rebuild_bm25_index:
            self._build_bm25_index(domain)

        # 3. Vector search
        vector_results = self._vector_search(query_embedding, domain, top_k * 2, filters)

        # 4. BM25 search
        bm25_results = self._bm25_search(query, domain, top_k * 2)

        # 5. Fuse scores
        combined = self._fuse_scores(vector_results, bm25_results)

        # 6. Post-filter by memory_type (BM25 doesn't support filters natively)
        if filters and "memory_type" in filters:
            combined = self._post_filter_memory_type(combined, domain, filters["memory_type"])

        # 7. Return top-k
        ranked = sorted(combined, key=lambda x: x.hybrid_score, reverse=True)
        return ranked[:top_k]

    def _get_embedding(self, text: str) -> list[float] | None:
        """Generate embedding for text using llama-server"""
        try:
            import os

            api_key = os.getenv("EMBEDDINGS_API_KEY", "")
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            response = requests.post(
                f"{self.embeddings_url}/v1/embeddings",
                headers=headers,
                json={"model": self.embedding_model, "input": text[:2000]},
                timeout=30,
            )
            response.raise_for_status()
            items = response.json().get("data", [])
            return items[0]["embedding"] if items else None
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return None

    # Map domains to their native Memgraph vector index names
    VECTOR_INDEX_MAP = {
        "memory": "memory_embedding_idx",
    }

    def _vector_search(
        self, query_embedding: list[float], domain: str, top_k: int, filters: dict | None = None
    ) -> dict[str, tuple[float, dict]]:
        """
        Perform vector similarity search.

        Uses Memgraph native vector_search.search when a HNSW vector index
        exists (Memory domain), falling back to client-side cosine for others.

        Args:
            query_embedding: Query embedding vector
            domain: Domain to search
            top_k: Number of results
            filters: Optional filters

        Returns:
            Dict mapping document_id -> (score, document_data)
        """
        node_label = self._get_node_label(domain)
        id_field = self._get_id_field(domain)
        embedding_field = self._get_embedding_field(domain)

        # Try Memgraph native vector_search.search if index exists for this domain
        index_name = self.VECTOR_INDEX_MAP.get(domain)
        if index_name:
            try:
                return self._vector_search_native(query_embedding, index_name, id_field, top_k, filters)
            except Exception as e:
                logger.warning(f"Native vector search failed, falling back to client-side: {e}")

        # Build filter clause for client-side fallback
        where_clauses = [f"d.{embedding_field} IS NOT NULL"]
        if filters:
            if "namespace" in filters:
                where_clauses.append(f"d.namespace = '{filters['namespace']}'")
            if "importance_threshold" in filters:
                where_clauses.append(f"d.importance >= {filters['importance_threshold']}")
            if "memory_type" in filters:
                where_clauses.append(f"d.memory_type = '{filters['memory_type']}'")
        where_clause = " AND ".join(where_clauses)

        return self._vector_search_client_side(
            query_embedding, node_label, id_field, embedding_field, where_clause, top_k
        )

    def _vector_search_native(
        self, query_embedding: list[float], index_name: str, id_field: str, top_k: int, filters: dict | None = None
    ) -> dict[str, tuple[float, dict]]:
        """
        Use Memgraph 3.8 native vector_search.search with HNSW index.
        Orders of magnitude faster than client-side cosine over 10K embeddings.
        """
        # Fetch more results than needed to allow post-filtering
        fetch_size = top_k * 3 if filters else top_k

        query = f"""
            CALL vector_search.search($index_name, $fetch_size, $query_vec)
            YIELD node, similarity
            RETURN coalesce(node.{id_field}, node.id) as id,
                   similarity as score,
                   node as document
        """

        with self.driver.session() as session:
            result = session.run(query, index_name=index_name, fetch_size=fetch_size, query_vec=query_embedding)

            vector_results = {}
            for record in result:
                doc_id = record["id"]
                if not doc_id:
                    continue
                score = record["score"]
                doc_data = dict(record["document"])

                # Apply post-filters
                if filters:
                    if "importance_threshold" in filters:
                        if (doc_data.get("importance") or 0) < filters["importance_threshold"]:
                            continue
                    if "memory_type" in filters:
                        if doc_data.get("memory_type") != filters["memory_type"]:
                            continue

                vector_results[doc_id] = (score, doc_data)
                if len(vector_results) >= top_k:
                    break

            logger.debug(
                f"Native vector search returned {len(vector_results)} results (Memgraph HNSW index: {index_name})"
            )
            return vector_results

    def _vector_search_client_side(
        self,
        query_embedding: list[float],
        node_label: str,
        id_field: str,
        embedding_field: str,
        where_clause: str,
        top_k: int,
    ) -> dict[str, tuple[float, dict]]:
        """
        Client-side vector search using custom cosine similarity.
        Used for Memgraph which doesn't have GDS library.
        """
        import numpy as np

        query = f"""
            MATCH (d:{node_label})
            WHERE {where_clause}
            RETURN d.{id_field} as id,
                   d.{embedding_field} as embedding,
                   d as document
            LIMIT 10000
        """

        try:
            with self.driver.session() as session:
                result = session.run(query)

                # Compute cosine similarity client-side
                query_vec = np.array(query_embedding)
                query_norm = np.linalg.norm(query_vec)

                similarities = []
                query_dim = len(query_embedding)
                skipped_dim_mismatch = 0

                for record in result:
                    doc_embedding = record["embedding"]
                    if not doc_embedding:
                        continue

                    # Skip embeddings with mismatched dimensions
                    if len(doc_embedding) != query_dim:
                        skipped_dim_mismatch += 1
                        continue

                    doc_vec = np.array(doc_embedding)
                    doc_norm = np.linalg.norm(doc_vec)

                    if query_norm > 0 and doc_norm > 0:
                        similarity = np.dot(query_vec, doc_vec) / (query_norm * doc_norm)
                        similarities.append(
                            {"id": record["id"], "score": float(similarity), "document": dict(record["document"])}
                        )

                if skipped_dim_mismatch > 0:
                    logger.debug(f"Skipped {skipped_dim_mismatch} docs with dimension mismatch (query: {query_dim})")

                # Sort and take top-k
                similarities.sort(key=lambda x: x["score"], reverse=True)
                top_results = similarities[:top_k]

                vector_results = {item["id"]: (item["score"], item["document"]) for item in top_results}

                logger.debug(f"Vector search returned {len(vector_results)} results (client-side cosine similarity)")
                return vector_results

        except Exception as e:
            logger.error(f"Client-side vector search failed: {e}")
            return {}

    def _bm25_search(self, query: str, domain: str, top_k: int) -> dict[str, float]:
        """
        Perform BM25 keyword search.

        Args:
            query: Query string
            domain: Domain to search
            top_k: Number of results

        Returns:
            Dict mapping document_id -> score
        """
        if domain not in self.bm25_retrievers:
            logger.warning(f"BM25 index not built for domain '{domain}', building now...")
            self._build_bm25_index(domain)

        try:
            results = self.bm25_retrievers[domain].search(query, top_k=top_k)
            bm25_scores = {r.document_id: r.score for r in results}
            if getattr(self, "bm25_delta_enabled", False):
                bm25_scores = self._merge_delta(domain, query, bm25_scores, top_k)
            logger.debug(f"BM25 search returned {len(bm25_scores)} results")
            return bm25_scores
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return {}

    def _fuse_scores(
        self, vector_results: dict[str, tuple[float, dict]], bm25_results: dict[str, float]
    ) -> list[HybridSearchResult]:
        """
        Fuse vector and BM25 scores using weighted combination.

        Args:
            vector_results: Dict of doc_id -> (vector_score, doc_data)
            bm25_results: Dict of doc_id -> bm25_score

        Returns:
            List of HybridSearchResult objects
        """
        # Collect all document IDs
        all_doc_ids = set(vector_results.keys()) | set(bm25_results.keys())

        combined = []
        for doc_id in all_doc_ids:
            # Get scores (default to 0 if missing)
            vector_score = vector_results.get(doc_id, (0.0, {}))[0]
            bm25_score = bm25_results.get(doc_id, 0.0)

            # Weighted fusion
            hybrid_score = self.vector_weight * vector_score + self.bm25_weight * bm25_score

            # Get document data (prefer from vector search as it's more complete)
            doc_data = vector_results.get(doc_id, (0.0, {}))[1]

            combined.append(
                HybridSearchResult(
                    document_id=doc_id,
                    hybrid_score=hybrid_score,
                    vector_score=vector_score,
                    bm25_score=bm25_score,
                    document_data=doc_data,
                )
            )

        logger.debug(f"Fused {len(combined)} results (vector: {len(vector_results)}, bm25: {len(bm25_results)})")

        return combined

    def _post_filter_memory_type(
        self, results: list[HybridSearchResult], domain: str, memory_type: str
    ) -> list[HybridSearchResult]:
        """
        Post-filter hybrid results by memory_type.

        Vector search already post-filters, but BM25-only results lack doc_data.
        This fetches memory_type from the graph for any results missing it,
        then filters the combined list.
        """
        if not results:
            return results

        # Separate: results with doc_data (from vector search) vs without (BM25-only)
        already_typed = []
        needs_lookup = []
        for r in results:
            if r.document_data and "memory_type" in r.document_data:
                if r.document_data["memory_type"] == memory_type:
                    already_typed.append(r)
            else:
                needs_lookup.append(r)

        if not needs_lookup:
            return already_typed

        # Batch-fetch memory_type for BM25-only results
        doc_ids = [r.document_id for r in needs_lookup]
        id_field = self._get_id_field(domain)
        node_label = self._get_node_label(domain)

        try:
            with self.driver.session() as session:
                query = f"""
                    MATCH (d:{node_label})
                    WHERE d.{id_field} IN $doc_ids
                    RETURN d.{id_field} as id, d.memory_type as memory_type
                """
                result = session.run(query, doc_ids=doc_ids)
                type_map = {r["id"]: r["memory_type"] for r in result}
        except Exception as e:
            logger.warning(f"Failed to fetch memory_type for post-filter: {e}")
            return already_typed

        # Filter BM25-only results
        for r in needs_lookup:
            if type_map.get(r.document_id) == memory_type:
                already_typed.append(r)

        logger.debug(f"Post-filter memory_type='{memory_type}': {len(results)} -> {len(already_typed)} results")
        return already_typed

    def _get_cache_path(self, domain: str) -> Path:
        """Get cache file path for domain's BM25 index"""
        return self.bm25_cache_dir / f"{domain}_bm25_50k.pkl"

    def _load_bm25_from_cache(self, domain: str) -> BM25Retriever | None:
        """Load BM25 index from cache if available"""
        cache_path = self._get_cache_path(domain)
        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    retriever = pickle.load(f)
                logger.info(f"✅ Loaded BM25 index from cache for '{domain}'")
                return retriever
            except Exception as e:
                logger.warning(f"Failed to load BM25 cache for '{domain}': {e}")
        return None

    def _save_bm25_to_cache(self, domain: str, retriever: BM25Retriever):
        """Save BM25 index to cache for faster startup next time"""
        cache_path = self._get_cache_path(domain)
        try:
            with open(cache_path, "wb") as f:
                pickle.dump(retriever, f, protocol=pickle.HIGHEST_PROTOCOL)
            # Watermark sidecar for the delta layer: what instant of graph
            # time the snapshot covers. Caches without a sidecar fall back to
            # file mtime; the delta is bounded by ENGRAM_BM25_DELTA_CAP.
            try:
                cache_path.with_name(f"{domain}_bm25_50k.watermark.json").write_text(
                    json.dumps({"built_at": datetime.now(UTC).isoformat(),
                                "docs": len(retriever.document_ids)}))
            except OSError:
                pass
            logger.info(f"💾 Saved BM25 index to cache for '{domain}'")
        except Exception as e:
            logger.warning(f"Failed to save BM25 cache for '{domain}': {e}")

    def _cache_watermark(self, domain: str) -> datetime:
        """Time the cached main index was built (sidecar, else file mtime)."""
        cache_path = self._get_cache_path(domain)
        side = cache_path.with_name(f"{domain}_bm25_50k.watermark.json")
        if side.exists():
            try:
                return datetime.fromisoformat(json.loads(side.read_text())["built_at"])
            except Exception:
                pass
        try:
            return datetime.fromtimestamp(cache_path.stat().st_mtime, tz=UTC)
        except OSError:
            return datetime(1970, 1, 1, tzinfo=UTC)

    def _parse_ts(self, raw) -> datetime | None:
        """Defensive ISO parse — writer formats vary (Z, +00:00, spaces)."""
        if not raw:
            return None
        s = str(raw).strip().replace("Z", "+00:00").replace(" ", "T", 1)
        try:
            dt = datetime.fromisoformat(s)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            return None

    def _build_bm25_delta(self, domain: str) -> BM25Retriever | None:
        """Index nodes created after the cached main index's watermark."""
        if domain != "memory":
            return None  # delta is scoped to the live-write domain only
        node_label = self._get_node_label(domain)
        id_field = self._get_id_field(domain)
        wm = self._cache_watermark(domain)
        try:
            with self.driver.session() as session:
                rows = session.run(
                    f"MATCH (d:{node_label}) RETURN d.{id_field} AS id, "
                    f"coalesce(d.created_at, d.timestamp) AS created").data()
                fresh = []
                for r in rows:
                    if not r["id"]:
                        continue
                    ts = self._parse_ts(r["created"])
                    if ts is not None and ts > wm:
                        fresh.append(r["id"])
                if not fresh:
                    return None
                fresh = fresh[: self.bm25_delta_cap]
                docs = []
                for chunk in [fresh[i:i + 500] for i in range(0, len(fresh), 500)]:
                    got = session.run(
                        f"UNWIND $ids AS mid MATCH (d:{node_label} {{{id_field}: mid}}) "
                        f"RETURN d.{id_field} AS id, d.content AS content, "
                        f"d.content_preview AS content_preview, d.title AS title, "
                        f"d.summary AS summary, d.context_tags AS tags", ids=chunk).data()
                    for g in got:
                        doc = {"id": g["id"]}
                        text = g["content"] or g["content_preview"] or g["title"] or ""
                        if text:
                            doc["content"] = text
                        if g["title"]:
                            doc["title"] = g["title"]
                        if g["tags"]:
                            doc["tags"] = g["tags"]
                        docs.append(doc)
                if not docs:
                    return None
                retriever = BM25Retriever(max_features=50000)
                retriever.index_documents(docs)
                logger.info(f"BM25 delta for '{domain}': +{len(docs)} post-watermark docs")
                return retriever
        except Exception as e:
            logger.warning(f"BM25 delta build failed (main index unaffected): {e}")
            return None

    def _delta_scores(self, domain: str, query: str, top_k: int) -> dict[str, float]:
        """(retriever, built_monotonic) kept per TTL; None retriever = negative cache."""
        now = time.monotonic()
        entry = self._bm25_delta.get(domain)
        if entry is None or (now - entry[1]) > self.bm25_delta_ttl:
            entry = (self._build_bm25_delta(domain), now)
            self._bm25_delta[domain] = entry
        if entry[0] is None:
            return {}
        try:
            return {r.document_id: r.score for r in entry[0].search(query, top_k=top_k)}
        except Exception:
            return {}

    def _merge_delta(self, domain: str, query: str, scores: dict[str, float],
                     top_k: int) -> dict[str, float]:
        """Union of main + delta scores, per-document max; TF-IDF scores share
        the ~0..1 scale so max() is a conservative, order-preserving merge."""
        delta = self._delta_scores(domain, query, top_k)
        if not delta:
            return scores
        merged = dict(scores)
        for doc_id, sc in delta.items():
            if doc_id not in merged or sc > merged[doc_id]:
                merged[doc_id] = sc
        return merged

    def _build_bm25_index(self, domain: str):
        """Build BM25 index for a domain (or load from cache)"""
        # Try loading from cache first
        cached_retriever = self._load_bm25_from_cache(domain)
        if cached_retriever:
            self.bm25_retrievers[domain] = cached_retriever
            return

        logger.info(f"Building BM25 index for domain '{domain}'...")

        node_label = self._get_node_label(domain)
        id_field = self._get_id_field(domain)

        # Fetch documents (no limit - index entire domain)
        # Include content_preview for Discovery domain which uses that instead of content
        query = f"""
            MATCH (d:{node_label})
            RETURN d.{id_field} as id,
                   d.content as content,
                   d.content_preview as content_preview,
                   d.title as title,
                   d.name as name,
                   d.summary as summary,
                   d.description as description,
                   d.file_path as file_path,
                   d.context_tags as tags
        """

        try:
            with self.driver.session() as session:
                result = session.run(query)

                documents = []
                for record in result:
                    doc = {"id": record["id"]}
                    # Add all available fields
                    # Use content_preview as content if content is missing (Discovery domain)
                    for field in [
                        "content",
                        "content_preview",
                        "title",
                        "name",
                        "summary",
                        "description",
                        "file_path",
                        "tags",
                    ]:
                        if record[field]:
                            # Map content_preview to content for BM25 indexing
                            if field == "content_preview" and not doc.get("content"):
                                doc["content"] = record[field]
                            else:
                                doc[field] = record[field]

                    if doc.get("id"):
                        documents.append(doc)

                # Vocab cap (ENGRAM_BM25_MAX_FEATURES). A small cap drops
                # distinctive rare terms and can bury the lexical chain-entry
                # node; raise it (e.g. 1000000) when lexical-entry recall matters.
                _mf = int(os.getenv("ENGRAM_BM25_MAX_FEATURES", "50000"))
                retriever = BM25Retriever(max_features=_mf)
                count = retriever.index_documents(documents)

                self.bm25_retrievers[domain] = retriever

                # Save to cache for faster startup next time
                self._save_bm25_to_cache(domain, retriever)

                logger.info(
                    f"Built BM25 index for '{domain}': {count} documents, {retriever.get_vocabulary_size()} terms"
                )

        except Exception as e:
            logger.error(f"Failed to build BM25 index for '{domain}': {e}")
            raise

    def _bm25_only_search(
        self, query: str, domain: str, top_k: int, filters: dict | None = None
    ) -> list[HybridSearchResult]:
        """Fallback to BM25-only search when vector search fails"""
        logger.warning("Using BM25-only search (no vector component)")

        bm25_results = self._bm25_search(query, domain, top_k)

        return [
            HybridSearchResult(
                document_id=doc_id, hybrid_score=score, vector_score=0.0, bm25_score=score, document_data=None
            )
            for doc_id, score in sorted(bm25_results.items(), key=lambda x: x[1], reverse=True)[:top_k]
        ]

    def _get_node_label(self, domain: str) -> str:
        """Get Neo4j node label for domain"""
        labels = {
            "memory": "Memory",
            "knowledge": "KnowledgeDocument",
            "code": "CodeSolution",
            "discovery": "Discovery",
        }
        if domain not in labels:
            raise ValueError(f"Unknown domain: {domain}")
        return labels[domain]

    def _get_id_field(self, domain: str) -> str:
        """Get ID field name for domain"""
        fields = {"memory": "memory_id", "knowledge": "document_id", "code": "solution_id", "discovery": "discovery_id"}
        if domain not in fields:
            raise ValueError(f"Unknown domain: {domain}")
        return fields[domain]

    def _get_embedding_field(self, domain: str) -> str:
        """Get embedding field name for domain"""
        fields = {
            "memory": "neural_embedding",
            "knowledge": "qwen3_embedding",
            "code": "qwen3_embedding",
            "discovery": "embedding",
        }
        return fields.get(domain, "qwen3_embedding")

    def get_statistics(self, domain: str) -> dict:
        """Get search engine statistics for a domain"""
        stats = {
            "domain": domain,
            "bm25_index_built": domain in self.bm25_retrievers,
            "weights": {"vector": self.vector_weight, "bm25": self.bm25_weight},
        }

        if domain in self.bm25_retrievers:
            retriever = self.bm25_retrievers[domain]
            stats["bm25"] = {
                "document_count": retriever.get_document_count(),
                "vocabulary_size": retriever.get_vocabulary_size(),
            }

        return stats

    def close(self):
        """Close Neo4j driver connection"""
        if self.driver:
            self.driver.close()
