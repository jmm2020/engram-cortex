"""
Auto-linking: wire each new engram to its nearest semantic neighbors.

Takes a raw neo4j driver (which speaks Bolt to Memgraph too); the MCP
server passes MemgraphDatabase.driver. Requires a vector index named
``memory_embedding_idx`` on :Memory(embedding) — see examples/seed_demo.py.
"""

import sys

# ─── Auto-Link Constants ───
AUTO_LINK_TOP_K = 5
AUTO_LINK_MIN_SIMILARITY = 0.70


def auto_link_memory(memory_id: str, embedding: list, driver) -> int:
    """Find semantically similar memories and create SEMANTIC_SIMILARITY edges at creation time.

    Every new memory gets linked to its nearest neighbors immediately,
    so MAGMA graph traversal can find it without waiting for MAGE enhancement.

    Args:
        driver: a neo4j GraphDatabase driver (works with Memgraph too).
    """
    if not embedding:
        return 0

    search_query = """
    CALL vector_search.search("memory_embedding_idx", $top_k, $embedding)
    YIELD node, similarity
    WITH node, similarity
    WHERE node.memory_id <> $memory_id AND similarity >= $min_sim
    RETURN node.memory_id AS similar_id, similarity
    ORDER BY similarity DESC
    """
    link_query = """
    MATCH (a:Memory {memory_id: $source_id}), (b:Memory {memory_id: $target_id})
    MERGE (a)-[r:SEMANTIC_SIMILARITY]-(b)
    SET r.score = $score, r.created_at = datetime(), r.method = 'auto_link'
    RETURN count(r) AS cnt
    """
    count = 0
    try:
        with driver.session() as session:
            similar = session.run(
                search_query,
                embedding=embedding,
                top_k=AUTO_LINK_TOP_K + 1,
                memory_id=memory_id,
                min_sim=AUTO_LINK_MIN_SIMILARITY,
            ).data()

            for rec in similar:
                result = session.run(
                    link_query,
                    source_id=memory_id,
                    target_id=rec["similar_id"],
                    score=rec["similarity"],
                ).data()
                if result:
                    count += result[0].get("cnt", 0)

        if count > 0:
            print(f"🔗 Auto-linked {memory_id} to {count} similar memories", file=sys.stderr)
    except Exception as e:
        print(f"⚠️ Auto-linking failed for {memory_id}: {e}", file=sys.stderr)
    return count
