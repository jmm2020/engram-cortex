#!/usr/bin/env python3
"""Seed a small SYNTHETIC demo cortex into Memgraph.

Loads ~58 engrams: a fictional open-source project ("Lumen", an agent
observability toolkit) plus a knowledge arc of pre-training techniques adapted
from pretrain-index.org (CC0) that demonstrates epistemic-tier tagging (T1
replicated results, T2 a single A/B, T5 an untested hypothesis). Wires typed
synapses (causal chains, SUPERSEDES, CONSOLIDATED_INTO spine, NEXT session
chains, MENTIONS), embeds every engram via the embeddings server, auto-links
SEMANTIC_SIMILARITY edges, and builds the BM25 index.

Nothing here is real data — it exists so you can exercise hybrid recall,
the association channel, plasticity, and the eval harness end to end.

Usage (from the repo root):
  MEMGRAPH_URI=bolt://localhost:7687 EMBEDDINGS_URL=http://localhost:8082 \
      python3 examples/seed_demo.py [--wipe]

Requires: a running Memgraph (docker compose up -d memgraph) and an
OpenAI-compatible embeddings endpoint (docker compose up -d embeddings).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engram_cortex.autolink import auto_link_memory  # noqa: E402
from engram_cortex.db import MEMORY_TYPE_LABELS, MemgraphDatabase  # noqa: E402

# Corpus data lives in demo_corpus.py (this file is the seeding logic).
from demo_corpus import E, EDGES, COMMUNITY, MENTIONS  # noqa: E402


def embed_batch(texts: list[str], url: str, model: str, key: str) -> list[list[float]]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{url}/v1/embeddings",
        data=json.dumps({"model": model, "input": texts}).encode(),
        headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())
    return [item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wipe", action="store_true", help="clear the target graph first (demo only)")
    args = ap.parse_args()

    uri = os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687")
    user = os.environ.get("MEMGRAPH_USER", "memgraph")
    password = os.environ.get("MEMGRAPH_PASSWORD", "memgraph")
    emb_url = os.environ.get("EMBEDDINGS_URL", "http://localhost:8082")
    emb_model = os.environ.get("EMBEDDING_MODEL", "qwen3-embedding")
    emb_key = os.environ.get("EMBEDDINGS_API_KEY", "")

    protected = os.environ.get("ENGRAM_PROTECTED_URI", "")
    if args.wipe and protected and protected in uri:
        print("REFUSED: --wipe against ENGRAM_PROTECTED_URI", file=sys.stderr)
        return 3

    db = MemgraphDatabase(uri, username=user, password=password)
    if args.wipe:
        db.execute_query("MATCH (n) DETACH DELETE n")
        print("wiped target graph")

    # 1. Embeddings (batched)
    print(f"embedding {len(E)} engrams via {emb_url} ...")
    vectors: list[list[float]] = []
    for i in range(0, len(E), 8):
        vectors.extend(embed_batch([e["content"][:4000] for e in E[i:i + 8]],
                                   emb_url, emb_model, emb_key))
    dim = len(vectors[0])
    print(f"embeddings: {len(vectors)} x {dim}-dim")

    # 2. Indexes: property index + native HNSW vector index
    db.execute_query("CREATE INDEX ON :Memory(memory_id)")
    try:
        db.execute_query("DROP VECTOR INDEX memory_embedding_idx")
    except Exception:
        pass
    db.execute_query(
        'CREATE VECTOR INDEX memory_embedding_idx ON :Memory(embedding) '
        f'WITH CONFIG {{"dimension": {dim}, "capacity": 10000, "metric": "cos"}}')
    print("vector index memory_embedding_idx created")

    # 3. Nodes
    base = datetime.now(timezone.utc) - timedelta(days=60)
    for i, (e, vec) in enumerate(zip(E, vectors)):
        ts = (base + timedelta(days=i, hours=i % 7)).isoformat(timespec="seconds")
        labels = ":".join(MEMORY_TYPE_LABELS.get(e["mt"], ["Memory", "Engram"]))
        preview = e["content"][:100] + ("..." if len(e["content"]) > 100 else "")
        db.execute_query(f"""
            CREATE (m:{labels} {{
                memory_id: $mid, content: $content, memory_type: $mt,
                importance: $imp, q_value: $imp, foresight: $foresight,
                perspective: $perspective, context_tags: $tags,
                timestamp: $ts, created_at: $ts, content_preview: $preview,
                source: 'demo_seed', access_count: 0,
                epistemic_tier: $tier,
                community_id: $cid, token_cost: $tok,
                embedding: $vec, neural_embedding: $vec,
                neural_embedding_model: $model, neural_embedding_dimensions: $dim
            }})""",
            mid=e["id"], content=e["content"], mt=e["mt"], imp=e["imp"],
            foresight=e["foresight"], perspective=e["perspective"], tags=e["tags"],
            tier=e.get("tier", ""),
            ts=ts, preview=preview, cid=COMMUNITY.get(e["id"], -1),
            tok=int(len(e["content"]) * 1.3), vec=vec, model=emb_model, dim=dim)
    print(f"created {len(E)} engrams")

    # 4. Typed synapses
    for src, rel, dst, phase in EDGES:
        db.execute_query(f"""
            MATCH (a:Memory {{memory_id: $s}}), (b:Memory {{memory_id: $d}})
            CREATE (a)-[r:{rel} {{confidence: 0.9, method: 'demo_seed',
                                  edu_phase: $phase, created_at: datetime()}}]->(b)""",
            s=src, d=dst, phase=phase)
    print(f"created {len(EDGES)} typed synapses")

    # 5. Entities + MENTIONS
    for _, ent in MENTIONS:
        db.execute_query("MERGE (e:Entity {name: $n})", n=ent)
    for mid, ent in MENTIONS:
        db.execute_query("""
            MATCH (m:Memory {memory_id: $m}), (e:Entity {name: $n})
            MERGE (m)-[:MENTIONS]->(e)""", m=mid, n=ent)
    print(f"created {len(set(e for _, e in MENTIONS))} entities + {len(MENTIONS)} MENTIONS edges")

    # 6. Semantic auto-links via the vector index
    linked = 0
    for e, vec in zip(E, vectors):
        linked += auto_link_memory(e["id"], vec, db.driver)
    print(f"auto-linked {linked} SEMANTIC_SIMILARITY edges")

    # 7. Degree-based PageRank proxy (stand-in for MAGE pagerank)
    db.execute_query("""
        MATCH (m:Memory)
        OPTIONAL MATCH (m)-[r]-()
        WITH m, count(r) AS deg
        SET m.degree_centrality = deg
        WITH max(deg) AS mx
        MATCH (m2:Memory)
        SET m2.pagerank_score = (coalesce(m2.degree_centrality, 0) + 1.0) / (mx + 1.0)""")

    # 8. BM25 index
    from engram_cortex.search.hybrid_search import HybridSearchEngine
    eng = HybridSearchEngine(neo4j_uri=uri, neo4j_user=user, neo4j_password=password,
                             embeddings_url=emb_url, embedding_model=emb_model)
    eng._build_bm25_index("memory")
    stats = eng.get_statistics("memory")
    eng.close()

    counts = db.execute_query(
        "MATCH (n:Memory) RETURN count(n) AS engrams")
    edges = db.execute_query("MATCH ()-[r]->() RETURN count(r) AS edges")
    db.close()
    print(f"SEED-DONE engrams={counts[0]['engrams']} edges={edges[0]['edges']} "
          f"bm25_docs={stats['bm25']['document_count']} vocab={stats['bm25']['vocabulary_size']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
