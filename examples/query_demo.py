#!/usr/bin/env python3
"""Run hybrid recall queries against the demo cortex and print results.

Exercises three recall modes:
  1. plain hybrid fusion (vector + BM25 + boosts)
  2. the cortex preset: BM25-seeded association channel with two-hop typed
     traversal (watch for is_association provenance in the output)
  3. an abstention probe (nonsense query — nothing should score high)

Usage (from the repo root, after examples/seed_demo.py):
  MEMGRAPH_URI=bolt://localhost:7687 EMBEDDINGS_URL=http://localhost:8082 \
      python3 examples/query_demo.py ["your own query"]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engram_cortex.search.enhanced_hybrid_search import (  # noqa: E402
    EnhancedHybridSearchEngine, SearchConfig)


def show(engine, query: str, top_k: int = 5) -> None:
    print("=" * 78)
    print(f"QUERY: {query}")
    results = engine.search(query, domain="memory", top_k=top_k)
    if not results:
        print("  (no results)")
        return
    for i, r in enumerate(results, 1):
        doc = r.document_data or {}
        preview = (doc.get("content") or "")[:140].replace("\n", " ")
        prov = ""
        if r.is_association:
            prov = f"  [ASSOCIATION via {r.source_edge}, hop {r.association_hops}, seed {r.association_seed}]"
        elif r.is_lexical_entry:
            prov = "  [lexical entry]"
        elif r.is_expansion:
            prov = f"  [expansion via {r.source_edge}]"
        print(f"  {i}. score={r.final_score:.4f} id={r.document_id} type={doc.get('memory_type')}{prov}")
        print(f"     {preview}")
    print()


def main() -> int:
    engine = EnhancedHybridSearchEngine(
        embeddings_url=os.getenv("EMBEDDINGS_URL", "http://localhost:8082"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "qwen3-embedding"),
        config=SearchConfig(enable_cross_encoder=False),
    )
    try:
        if len(sys.argv) > 1:
            show(engine, " ".join(sys.argv[1:]))
            return 0

        # 1. Plain hybrid fusion — single-hop semantic recall.
        show(engine, "why did the nightly backfill run out of memory")

        # 2. Cortex preset — the association channel walks typed causal edges
        #    from BM25 seeds. The milestone (a4) is two hops from the failure
        #    (a1): a1 -RESOLVED_BY-> a3 -CAUSED-> a4.
        os.environ["ENGRAM_CORTEX_PRESET"] = "1"
        preset_engine = EnhancedHybridSearchEngine(
            embeddings_url=os.getenv("EMBEDDINGS_URL", "http://localhost:8082"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "qwen3-embedding"),
            config=SearchConfig(enable_cross_encoder=False),
        )
        try:
            show(preset_engine, "backfill streaming fix milestone analytics rollup unblocked")
            show(preset_engine, "what resolved the ingest out-of-memory failure")
        finally:
            preset_engine.close()

        # 3. Abstention probe — nonsense; top score should be low.
        show(engine, "zibble quax flurb mivock trandil")
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())