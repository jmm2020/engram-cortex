"""engram-query CLI: hybrid recall against a running cortex.

Usage:
  engram-query "why did the ingest pipeline fail" --top-k 5
  engram-query "what fixed the vector index drift" --association
  python -m engram_cortex.cli "recent breakthroughs" --detail full

Env: MEMGRAPH_URI, EMBEDDINGS_URL, EMBEDDING_MODEL, EMBEDDINGS_API_KEY,
ENGRAM_BM25_CACHE_DIR (same as the MCP server).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .search.enhanced_hybrid_search import EnhancedHybridSearchEngine, SearchConfig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Hybrid recall against an engram cortex")
    ap.add_argument("query", help="natural-language or keyword query")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--uri", default=None, help="Memgraph bolt URI (default: MEMGRAPH_URI)")
    ap.add_argument("--embeddings-url", default=None, help="default: EMBEDDINGS_URL")
    ap.add_argument("--association", action="store_true",
                    help="enable the cortex preset (lexical entry + association channel + 2-hop expansion)")
    ap.add_argument("--plasticity", action="store_true",
                    help="read edge plastic_weight in association scoring (ENGRAM_EDGE_PLASTICITY)")
    ap.add_argument("--cross-encoder", action="store_true",
                    help="enable cross-encoder re-ranking (needs sentence-transformers)")
    ap.add_argument("--detail", choices=["summary", "full"], default="summary")
    ap.add_argument("--json", action="store_true", help="emit raw JSON results")
    args = ap.parse_args(argv)

    if args.uri:
        os.environ["MEMGRAPH_URI"] = args.uri
    if args.association:
        os.environ["ENGRAM_CORTEX_PRESET"] = "1"
    if args.plasticity:
        os.environ["ENGRAM_EDGE_PLASTICITY"] = "1"

    config = SearchConfig(enable_cross_encoder=args.cross_encoder)
    engine = EnhancedHybridSearchEngine(
        embeddings_url=args.embeddings_url or os.getenv("EMBEDDINGS_URL", "http://localhost:8082"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "qwen3-embedding"),
        config=config,
    )
    try:
        results = engine.search(args.query, domain="memory", top_k=args.top_k)
    finally:
        engine.close()

    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2, default=str))
        return 0

    if not results:
        print("no results")
        return 0
    print(f"query: {args.query!r}  ({len(results)} results)\n")
    for i, r in enumerate(results, 1):
        doc = r.document_data or {}
        preview = (doc.get("content") or r.content_preview or "")[:160].replace("\n", " ")
        tags = []
        if r.is_association:
            tags.append(f"assoc:{r.source_edge} hop={r.association_hops} seed={r.association_seed}")
        elif r.is_lexical_entry:
            tags.append("lexical-entry")
        elif r.is_expansion:
            tags.append(f"expansion:{r.source_edge}")
        tagstr = f"  [{'; '.join(tags)}]" if tags else ""
        print(f"{i:2}. {r.final_score:.4f}  {r.document_id}  ({doc.get('memory_type', '?')}){tagstr}")
        print(f"    {preview}")
        if args.detail == "full":
            print(f"    vector={r.vector_score:.4f} bm25={r.bm25_score:.4f} hybrid={r.hybrid_score:.4f} "
                  f"importance_boost={r.importance_boost:.3f} recency_boost={r.recency_boost:.3f} "
                  f"graph_boost={r.graph_boost:.3f}")
            if doc.get("foresight"):
                print(f"    foresight: {doc['foresight']}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())