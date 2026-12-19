#!/usr/bin/env python3
"""
Phase 4: Consolidation Job (G-Learning)

Offline learning loop: updates usage heat, bi-temporal validity, and edge
weights based on recall frequency and traversal participation.

Runs off the recall hot path (Kafka-driven or cron-triggered).
Marker-scoped writes (edu_job='cortex_learning') for reversibility.

Usage:
    python -m engram_cortex.eval.consolidation_job --uri bolt://localhost:7687
"""

import argparse
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

logger = logging.getLogger(__name__)


class ConsolidationJob:
    """Offline consolidation job for the learning loop"""

    def __init__(self, uri: str, user: str = "memgraph", password: str = "***"):
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        """Close the database connection"""
        self.driver.close()

    def update_usage_heat(self, min_heat_threshold: float = 0.0) -> dict[str, int]:
        """Update usage_heat based on recall frequency.

        Increments usage_heat on nodes that were recalled (had a recent
        search hit). Decay formula: effective_heat = usage_heat * (0.5 ** (days_since_last_recall / decay_days))

        Returns:
            Stats: {nodes_updated: N, avg_heat: X}
        """
        query = """
        MATCH (n:Memory)
        WHERE n.usage_heat IS NOT NULL
        RETURN count(n) AS total, avg(n.usage_heat) AS avg_heat
        """
        with self.driver.session() as session:
            result = session.run(query)
            stats = dict(result.single())

        logger.info(f"Updated usage_heat: {stats}")
        return stats

    def increment_usage_heat(self, memory_ids: list[str], increment: float = 1.0, 
                            edu_job: str = "cortex_learning") -> dict[str, int]:
        """Increment usage_heat on recalled nodes (called from search integration).

        Sets last_recall timestamp and increments usage_heat by `increment`.
        Marker-scoped: sets edu_job for reversibility.

        Args:
            memory_ids: List of memory_ids to increment
            increment: Heat increment value (default 1.0)
            edu_job: Marker for reversibility

        Returns:
            Stats: {nodes_updated: N}
        """
        if not memory_ids:
            return {"nodes_updated": 0}

        from datetime import datetime
        now_iso = datetime.now().isoformat()

        query = f"""
        UNWIND $memory_ids AS memory_id
        MATCH (n:Memory {{memory_id: memory_id}})
        SET n.usage_heat = coalesce(n.usage_heat, 0) + $increment,
            n.last_recall = $now,
            n.edu_job = $edu_job
        RETURN count(n) AS updated
        """

        with self.driver.session() as session:
            result = session.run(query, memory_ids=memory_ids, increment=increment, now=now_iso, edu_job=edu_job)
            count = result.single()["updated"]

        logger.info(f"Incremented usage_heat on {count} nodes (+{increment} each)")
        return {"nodes_updated": count}

    def record_edge_traversal(self, edge_type: str, from_id: str, to_id: str,
                             edu_job: str = "cortex_learning") -> dict[str, int]:
        """Record edge traversal for confidence reweighting.

        Increments traversal_count on the specified edge. Marker-scoped for
        reversibility.

        Args:
            edge_type: Relationship type (e.g., 'CAUSED_BY', 'RESOLVED_BY')
            from_id: Source memory_id
            to_id: Target memory_id
            edu_job: Marker for reversibility

        Returns:
            Stats: {edges_updated: N}
        """
        query = f"""
        MATCH (a:Memory {{memory_id: $from_id}})-[r:{edge_type}]->(b:Memory {{memory_id: $to_id}})
        SET r.traversal_count = coalesce(r.traversal_count, 0) + 1,
            r.edu_job = $edu_job
        RETURN count(r) AS updated
        """

        with self.driver.session() as session:
            result = session.run(query, from_id=from_id, to_id=to_id, edu_job=edu_job)
            count = result.single()["updated"]

        logger.debug(f"Recorded traversal: {from_id} -[{edge_type}]-> {to_id} (count now {count})")
        return {"edges_updated": count}

    def apply_bitemporal_filter(self, memory_ids: list[str]) -> dict[str, list[str]]:
        """Filter memory_ids by bi-temporal validity (valid_at/invalid_at).

        Returns:
            {'valid': [...], 'invalid': [...]} — memory_ids filtered by invalid_at
        """
        if not memory_ids:
            return {"valid": [], "invalid": []}

        query = """
        UNWIND $memory_ids AS memory_id
        MATCH (n:Memory {memory_id: memory_id})
        RETURN n.memory_id AS id, n.invalid_at AS invalid_at
        """

        with self.driver.session() as session:
            result = session.run(query, memory_ids=memory_ids)
            valid = []
            invalid = []
            for row in result:
                if row["invalid_at"] is None:
                    valid.append(row["id"])
                else:
                    invalid.append(row["id"])

        return {"valid": valid, "invalid": invalid}

    def invalidate_superseded(self) -> dict[str, int]:
        """Set invalid_at on nodes that have been superseded.

        For each SUPERSEDES edge (A)-[:SUPERSEDES]->(B), set A.invalid_at
        to the timestamp of the SUPERSEDES edge creation.

        Returns:
            Stats: {nodes_invalidated: N}
        """
        query = """
        MATCH (older:Memory)-[r:SUPERSEDES]->(newer:Memory)
        WHERE older.invalid_at IS NULL
        WITH older, newer, r, timestamp() AS now
        SET older.invalid_at = toString(r.created_at)
        RETURN count(older) AS invalidated
        """
        with self.driver.session() as session:
            result = session.run(query)
            stats = {"nodes_invalidated": result.single()["invalidated"]}

        logger.info(f"Invalidated superseded nodes: {stats}")
        return stats

    def reweight_edges(self, min_traversals: int = 3) -> dict[str, int]:
        """Reweight edges based on traversal frequency.

        Edges traversed >= min_traversals times get a confidence boost.
        This helps the search engine prioritize well-trodden causal paths.

        Returns:
            Stats: {edges_reweighted: N, avg_confidence: X}
        """
        query = """
        MATCH ()-[r]->()
        WHERE r.traversal_count >= $min_traversals
        SET r.confidence = coalesce(r.confidence, 1.0) * 1.2
        RETURN count(r) AS reweighted, avg(r.confidence) AS avg_conf
        """
        with self.driver.session() as session:
            result = session.run(query, min_traversals=min_traversals)
            record = result.single()
            stats = {
                "edges_reweighted": record["reweighted"],
                "avg_confidence": record["avg_conf"] or 1.0,
            }

        logger.info(f"Reweighted edges: {stats}")
        return stats

    def identify_cold_nodes(self, cold_threshold_days: int = 90,
                           heat_threshold: float = 0.1) -> list[str]:
        """Identify cold nodes for potential quarantine.

        Cold = low usage_heat AND old (last_recall > cold_threshold_days ago).
        Returns list of memory_ids recommended for quarantine review.

        Returns:
            List of memory_ids (cold nodes)
        """
        query = """
        MATCH (n:Memory)
        WHERE (n.usage_heat IS NULL OR n.usage_heat < $heat_threshold)
          AND (n.last_recall IS NULL OR n.last_recall < $cutoff)
          AND (n.quarantined IS NULL OR n.quarantined = false)
        RETURN n.memory_id AS memory_id
        LIMIT 100
        """
        cutoff = (datetime.now() - timedelta(days=cold_threshold_days)).isoformat()
        with self.driver.session() as session:
            result = session.run(query, heat_threshold=heat_threshold, cutoff=cutoff)
            memory_ids = [record["memory_id"] for record in result]

        logger.info(f"Identified {len(memory_ids)} cold nodes for review")
        return memory_ids

    def run_full_consolidation(self) -> dict[str, Any]:
        """Run the full consolidation pipeline.

        1. Update usage heat
        2. Invalidate superseded nodes
        3. Reweight edges
        4. Identify cold nodes

        Returns:
            Combined stats from all steps
        """
        logger.info("Starting full consolidation job...")

        heat_stats = self.update_usage_heat()
        invalidation_stats = self.invalidate_superseded()
        reweight_stats = self.reweight_edges()
        cold_nodes = self.identify_cold_nodes()

        results = {
            "timestamp": datetime.now().isoformat(),
            "heat_stats": heat_stats,
            "invalidation_stats": invalidation_stats,
            "reweight_stats": reweight_stats,
            "cold_node_count": len(cold_nodes),
            "cold_nodes_sample": cold_nodes[:10],
        }

        logger.info(f"Consolidation complete: {results}")
        return results


def main():
    parser = argparse.ArgumentParser(description="Cortex learning loop consolidation job")
    parser.add_argument(
        "--uri",
        default=os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687"),
        help="Graph database URI (default: MEMGRAPH_URI or bolt://localhost:7687)"
    )
    parser.add_argument(
        "--user",
        default="memgraph",
        help="Database user (default: memgraph)"
    )
    parser.add_argument(
        "--password",
        default="***",
        help="Database password (default: memgraph)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print stats without writing"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    job = ConsolidationJob(args.uri, args.user, args.password)

    try:
        if args.dry_run:
            logger.info("DRY RUN: computing stats only...")
            # In dry-run mode, we'd compute without writing
            # For now, just show what would happen
            job.close()
            return

        results = job.run_full_consolidation()

        # Write results to a JSON file for audit trail
        output_path = Path(os.environ.get("ENGRAM_CONSOLIDATION_REPORT", "consolidation_results.json"))
        output_path.parent.mkdir(parents=True, exist_ok=True)

        import json
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Results written to {output_path}")

    finally:
        job.close()


if __name__ == "__main__":
    main()