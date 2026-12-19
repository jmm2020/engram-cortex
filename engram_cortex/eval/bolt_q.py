"""Quick bolt query against a URI given as argv[1]."""
import sys
from neo4j import GraphDatabase

drv = GraphDatabase.driver(sys.argv[1])
with drv.session() as s:
    for q in [
        "MATCH (n) RETURN count(n) AS nodes",
        "MATCH ()-[r]->() RETURN count(r) AS edges",
        # NOTE: edu_phase is written as an INTEGER (hygiene.py:1, mine_causal.py:2).
        # Comparing to the string '2' silently matches nothing.
        "MATCH ()-[r]->() WHERE r.edu_phase = 2 RETURN type(r) AS rel, count(*) AS n ORDER BY n DESC",
        "MATCH ()-[r]->() WHERE r.miner = 'xref' RETURN count(r) AS xref",
    ]:
        rec = list(s.run(q))
        print(q.split(" RETURN ")[0][-40:], "->", [dict(x) for x in rec][:6])
drv.close()
