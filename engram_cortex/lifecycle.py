#!/usr/bin/env python3
"""Opportunity-relative usage-rate lifecycle for the memory cortex.

Borrowed from AutoHarness's skill lifecycle and adapted to an episodic/semantic
graph: rank memories by *recall rate* (loads / opportunities), not absolute age,
and surface archive CANDIDATES for review — never auto-delete.

Concepts
--------
- opportunity: the number of searches a memory has been available for. A single
  global counter (a ``Meta`` node) increments once per search (O(1)); each memory
  records ``created_at_search`` at creation. opportunity = search_count - created_at_search.
- load (``usage_heat``): the memory was returned in top-k results (adherence).
- view (``view_count``): the memory was read in detail (recall value, not adherence).
- rate = usage_heat / max(opportunity, 1). Opportunity-relative, so idle time does
  not age a memory out (a closed laptop penalizes nothing).
- probation: opportunity < MIN_OPPORTUNITIES -> exempt from pruning.
- graduation: mature AND never loaded AND never viewed -> archive candidate.
- capacity: only when the mature pool exceeds CAP do lowest-rate excess become
  candidates — contention is the only death.

Archive, never delete: candidates set ``_archived`` (revivable) only after a human
review gate. Marker-scoped ``edu_job='usage_lifecycle'`` for reversibility.

Run:
  python -m engram_cortex.lifecycle report [--min-opportunities 50] [--cap N]
"""
import argparse
import json
import os
from typing import Any

from neo4j import GraphDatabase


def _driver():
    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    user = os.getenv("MEMGRAPH_USER", "neo4j")
    pw = os.getenv("MEMGRAPH_PASSWORD", "")
    return GraphDatabase.driver(uri, auth=(user, pw))


class UsageLifecycle:
    def __init__(self, driver=None):
        self.driver = driver or _driver()

    def close(self):
        self.driver.close()

    def bump_search_counter(self) -> int:
        """Call once per search (O(1)). The opportunity denominator."""
        q = """
        MERGE (meta:Meta {key: 'usage_lifecycle'})
        SET meta.search_count = coalesce(meta.search_count, 0) + 1
        RETURN meta.search_count AS c
        """
        with self.driver.session() as s:
            return s.run(q).single()["c"]

    def get_search_count(self) -> int:
        q = "MATCH (meta:Meta {key:'usage_lifecycle'}) RETURN coalesce(meta.search_count,0) AS c"
        with self.driver.session() as s:
            r = s.run(q).single()
            return r["c"] if r else 0

    def record_load(self, memory_ids: list, increment: float = 1.0):
        """A LOAD: returned in search/priming results."""
        if not memory_ids:
            return
        q = """
        MATCH (m:Memory) WHERE m.memory_id IN $ids
        SET m.usage_heat = coalesce(m.usage_heat,0) + $inc,
            m.last_recall = datetime(), m.edu_job = 'usage_lifecycle'
        """
        with self.driver.session() as s:
            s.run(q, ids=memory_ids, inc=increment)

    def record_view(self, memory_id: str):
        """A VIEW: read in detail (get_memory_detail)."""
        q = """
        MATCH (m:Memory {memory_id:$id})
        SET m.view_count = coalesce(m.view_count,0) + 1, m.edu_job='usage_lifecycle'
        """
        with self.driver.session() as s:
            s.run(q, id=memory_id)

    def compute_rates(self, min_opportunities: int = 50) -> dict:
        sc = self.get_search_count()
        q = """
        MATCH (m:Memory)
        WHERE coalesce(m._archived,false)=false AND coalesce(m._superseded,false)=false
        WITH m, $sc AS sc, ($sc - coalesce(m.created_at_search,0)) AS opp,
             coalesce(m.usage_heat,0) AS heat, coalesce(m.view_count,0) AS views
        RETURN count(m) AS total,
               sum(CASE WHEN opp < $min THEN 1 ELSE 0 END) AS probation,
               sum(CASE WHEN opp >= $min THEN 1 ELSE 0 END) AS mature,
               sum(CASE WHEN opp >= $min AND heat=0 AND views=0 THEN 1 ELSE 0 END) AS never_used,
               avg(CASE WHEN opp>0 THEN heat/opp ELSE 0 END) AS avg_rate
        """
        with self.driver.session() as s:
            stats = dict(s.run(q, sc=sc, min=min_opportunities).single())
        stats["search_count"] = sc
        return stats

    def candidates(self, min_opportunities: int = 50, cap: int = None, limit: int = 200) -> dict:
        """Archive CANDIDATES with evidence — no archiving (review gate)."""
        sc = self.get_search_count()
        stats = self.compute_rates(min_opportunities)
        gq = """
        MATCH (m:Memory)
        WHERE coalesce(m._archived,false)=false AND coalesce(m._superseded,false)=false
        WITH m, ($sc - coalesce(m.created_at_search,0)) AS opp,
             coalesce(m.usage_heat,0) AS heat, coalesce(m.view_count,0) AS views
        WHERE opp >= $min AND heat=0 AND views=0
        RETURN m.memory_id AS id, coalesce(m.content_preview, substring(m.content,0,80)) AS preview,
               opp AS opportunity, heat AS loads, views AS views, 'graduation' AS reason
        ORDER BY m.created_at ASC LIMIT $limit
        """
        with self.driver.session() as s:
            graduation = [dict(r) for r in s.run(gq, sc=sc, min=min_opportunities, limit=limit)]
        capacity = []
        if cap is not None and stats.get("mature", 0) > cap:
            cq = """
            MATCH (m:Memory)
            WHERE coalesce(m._archived,false)=false AND coalesce(m._superseded,false)=false
            WITH m, ($sc - coalesce(m.created_at_search,0)) AS opp,
                 coalesce(m.usage_heat,0) AS heat, coalesce(m.view_count,0) AS views
            WHERE opp >= $min
            WITH m, opp, heat, views, (heat / CASE WHEN opp>0 THEN opp ELSE 1 END) AS rate
            ORDER BY rate ASC, opp DESC LIMIT $excess
            RETURN m.memory_id AS id, coalesce(m.content_preview, substring(m.content,0,80)) AS preview,
                   opp AS opportunity, heat AS loads, views AS views, rate, 'capacity' AS reason
            """
            with self.driver.session() as s:
                capacity = [dict(r) for r in s.run(cq, sc=sc, min=min_opportunities, excess=stats["mature"] - cap)]
        return {"search_count": sc, "stats": stats, "graduation_candidates": graduation,
                "capacity_candidates": capacity,
                "note": "CANDIDATES ONLY — review before archiving; archive never delete."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["report"])
    ap.add_argument("--min-opportunities", type=int, default=50)
    ap.add_argument("--cap", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    lc = UsageLifecycle()
    try:
        report = lc.candidates(min_opportunities=args.min_opportunities, cap=args.cap)
        s = report["stats"]
        print(f"search_count={report['search_count']} total={s.get('total')} "
              f"probation={s.get('probation')} mature={s.get('mature')} never_used={s.get('never_used')}")
        print(f"graduation={len(report['graduation_candidates'])} capacity={len(report['capacity_candidates'])}")
        if args.out:
            with open(args.out, "w") as f:
                json.dump(report, f, indent=2, default=str)
            print(f"written: {args.out}")
    finally:
        lc.close()


if __name__ == "__main__":
    main()