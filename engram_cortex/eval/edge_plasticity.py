#!/usr/bin/env python3
"""Edge plasticity — Hebbian reinforcement of causal synapses on recall success.

Synapses that participate in successful recall strengthen; unused synapses
decay. TRAIN on an evalset: BM25-seed causal traversal (mirrors the
association channel); edges traversed in questions where the gold is reached
are reinforced (plastic_weight x1.25, cap 2.0); ALL causal edges decay
(x0.97, floor 0.3) so unused synapses weaken. At query time set
ENGRAM_EDGE_PLASTICITY=on so the association channel reads plastic_weight.
Marker edu_job='edge_plasticity', originals in plastic_weight_pre;
--revert restores them. Dry-run by default.

Run:
  python -m engram_cortex.eval.edge_plasticity --uri bolt://localhost:7687 \
      --train evalset.json [--apply|--revert]
"""
import argparse
import json
import os
import sys
from pathlib import Path

from neo4j import GraphDatabase

RELS = ["CAUSED_BY", "CAUSED", "RESOLVED_BY", "SUPERSEDES", "CONSOLIDATED_INTO"]
DECAY, FLOOR = 0.97, 0.3
REWARD, CAP = 1.25, 2.0


def get_engine(uri):
    os.environ["MEMGRAPH_URI"] = uri
    from engram_cortex.search.enhanced_hybrid_search import EnhancedHybridSearchEngine, SearchConfig
    eng = EnhancedHybridSearchEngine(
        embeddings_url=os.environ.get("EMBEDDINGS_URL", "http://localhost:8082"))
    return eng, SearchConfig()


def bm25_seeds(eng, cfg, query, n=10):
    try:
        de = eng._get_domain_engine("memory")
        return dict(de._bm25_search(query, "memory", n))
    except Exception as e:
        print("bm25 fail:", e)
        return {}


def traverse(drv, seeds, gold, hops=2):
    """Walk causal edges from BM25 seeds; return (gold_reached, traversed_edge_ids)."""
    frontier = set(seeds)
    traversed = set()
    reached = False
    with drv.session() as s:
        for _ in range(hops):
            if not frontier:
                break
            rows = list(s.run(
                "MATCH (c:Memory)-[r]-(n:Memory) WHERE c.memory_id IN $ids "
                "AND type(r) IN $rels AND coalesce(n.quarantined,false)=false "
                "RETURN c.memory_id AS cid, n.memory_id AS nid, id(r) AS eid",
                ids=list(frontier), rels=RELS))
            nxt = set()
            for row in rows:
                traversed.add(row["eid"])
                if row["nid"] == gold:
                    reached = True
                if row["nid"] not in seeds:
                    nxt.add(row["nid"])
            frontier = nxt
    return reached, traversed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default=os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687"))
    ap.add_argument("--train", default="evalset.json")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="override the ENGRAM_PROTECTED_URI apply guard")
    ap.add_argument("--hops", type=int, default=2)
    a = ap.parse_args()
    protected = os.environ.get("ENGRAM_PROTECTED_URI", "")
    if protected and protected in a.uri and a.apply and not a.force:
        print("REFUSED: apply against ENGRAM_PROTECTED_URI requires --force"); return 3
    drv = GraphDatabase.driver(a.uri, auth=(os.environ.get("MEMGRAPH_USER", "memgraph"),
                                           os.environ.get("MEMGRAPH_PASSWORD", "memgraph")))
    with drv.session() as s:
        if a.revert:
            s.run("MATCH ()-[r]->() WHERE r.edu_job='edge_plasticity' "
                  "SET r.plastic_weight = r.plastic_weight_pre "
                  "REMOVE r.plastic_weight_pre, r.edu_job, r.edu_phase")
            n = s.run("MATCH ()-[r]->() WHERE r.edu_job='edge_plasticity' RETURN count(r) AS n").single()["n"]
            print(f"reverted; remaining edge_plasticity-tagged: {n}"); return 0
    es = json.load(open(a.train))
    qs = [q for q in es["questions"] if q.get("gold_id") and q.get("query")]
    eng, cfg = get_engine(a.uri)
    success_edges = set()
    n_reached = 0
    for q in qs:
        seeds = bm25_seeds(eng, cfg, q["query"])
        if not seeds:
            continue
        reached, traversed = traverse(drv, seeds, q["gold_id"], a.hops)
        if reached:
            n_reached += 1
            success_edges |= traversed
    print(f"train questions: {len(qs)} | gold reached via causal traversal: {n_reached} "
          f"| successful traversed edges: {len(success_edges)}")
    if not a.apply:
        print("DRY RUN — nothing written. --apply to reinforce."); return 0
    with drv.session() as s:
        # decay ALL causal edges (unused weaken), preserving originals once.
        # Memgraph has no scalar max()/min() — use CASE WHEN.
        s.run("MATCH ()-[r]->() WHERE type(r) IN $rels "
              "SET r.plastic_weight_pre = coalesce(r.plastic_weight_pre, coalesce(r.plastic_weight,1.0)), "
              "r.plastic_weight = CASE WHEN coalesce(r.plastic_weight,1.0)*$decay < $floor "
              "                       THEN $floor ELSE coalesce(r.plastic_weight,1.0)*$decay END, "
              "r.edu_job='edge_plasticity', r.edu_phase=5", rels=RELS, floor=FLOOR, decay=DECAY)
        # reinforce successful edges
        s.run("UNWIND $eids AS eid MATCH ()-[r]->() WHERE id(r)=eid "
              "SET r.plastic_weight = CASE WHEN r.plastic_weight*$reward > $cap "
              "                           THEN $cap ELSE r.plastic_weight*$reward END",
              eids=list(success_edges), cap=CAP, reward=REWARD)
        n = s.run("MATCH ()-[r]->() WHERE r.edu_job='edge_plasticity' RETURN count(r) AS n").single()["n"]
        hi = s.run("MATCH ()-[r]->() WHERE r.edu_job='edge_plasticity' AND r.plastic_weight>1.0 RETURN count(r) AS n").single()["n"]
    print(f"applied: {n} causal edges tagged | reinforced (>1.0): {hi}")
    drv.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())