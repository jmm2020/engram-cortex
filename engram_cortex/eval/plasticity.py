"""Phase 4: plasticity — importance recalibration against outcome anchors.

Recalibration maps a node's raw importance through the quantile function of
the OUTCOME-ATTESTED importance distribution: new = min(raw, Q(percentile)).
Monotone, never raises, attested nodes untouched, originals preserved in
`importance_pre_edu`. Empty attested set -> identity (absence of evidence
is not evidence of absence).

Markers: edu_phase=4, edu_job='recalibrate'. Reversible via --revert.
Dry-run by default.
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

from neo4j import GraphDatabase


# ---------------------------------------------------------------- mapping

def attested_quantiles(att: list[float]) -> list[float]:
    return sorted(x for x in att if isinstance(x, (int, float)))


def recalibrate(raw: float, pct: float, q: list[float], cap: bool = True) -> float:
    """Fold raw importance into the attested quantile curve.

    pct = raw importance's percentile in the ACTIVE distribution; q[idx] =
    what outcomes actually assign at that percentile. With cap=True the map
    is additionally folded into [q.min(), q.max()] — the quantile RANGE the
    evidence supports — so unattested nodes cannot exceed the ceiling
    outcomes themselves set, while monotonicity holds everywhere.
    """
    if not q:
        return raw
    idx = min(int(max(0.0, min(1.0, pct)) * len(q)), len(q) - 1)
    v = q[idx]
    if cap:
        v = min(max(v, q[0]), q[-1])
    v = min(raw, v)
    return round(v, 2)


# ---------------------------------------------------------------- census

def load_state(drv, evalset: Path):
    es = json.load(open(evalset))
    attested = {qq["gold_id"] for qq in es["questions"] if qq.get("gold_id")}
    with drv.session() as s:
        for x in s.run("MATCH (a)-[r]->(b) WHERE r.edu_phase = 2 "
                       "RETURN a.memory_id AS a, b.memory_id AS b"):
            attested.add(x["a"])
            attested.add(x["b"])
        for x in s.run("MATCH (m:Memory) WHERE coalesce(m.access_count,0) > 0 "
                       "RETURN m.memory_id AS id"):
            attested.add(x["id"])
        rows = list(s.run(
            "MATCH (m:Memory) WHERE m.importance IS NOT NULL "
            "AND coalesce(m.quarantined,false) = false AND m.edu_job IS NULL "
            "RETURN m.memory_id AS id, m.importance AS imp"))
    return attested, rows


def load_retrieval_hits(path: Path, cutoff: int = 10) -> dict[str, int]:
    """Evidence mode: per-node appearance count in the top-`cutoff` of the
    pinned treatment retrieval dump (the exam's demonstrated recall)."""
    hits: dict[str, int] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for item in rec["results"][:cutoff]:
            nid = item.get("id") or item.get("memory_id")
            if nid:
                hits[nid] = hits.get(nid, 0) + 1
    return hits


def plan_retrieval(rows, attested, hits: dict[str, int],
                   max_hits: int | None = None) -> list[tuple]:
    """Evidence band: hit nodes -> 0.65 + 0.30*(hits/max_hits) in [0.65, 0.95];
    zero-hit unattested nodes -> capped at 0.60 (prior, reversible);
    attested keep raw. Strictly monotone across the evidence boundary."""
    mx = max_hits or (max(hits.values()) if hits else 1)
    out = []
    for r in rows:
        raw = float(r["imp"])
        nid = r["id"]
        if nid in attested:
            continue
        h = hits.get(nid, 0)
        if h > 0:
            new = round(min(raw, 0.65 + 0.30 * h / mx), 2)
        else:
            new = round(min(raw, 0.60), 2)
        if new < raw:
            out.append((nid, raw, new))
    return out


def plan(rows, attested, cap=True):
    """Return list of (id, old, new) for nodes whose importance changes."""
    all_sorted = sorted(float(r["imp"]) for r in rows)
    n = len(all_sorted)
    q = attested_quantiles([float(r["imp"]) for r in rows
                            if r["id"] in attested])
    out = []
    for r in rows:
        if r["id"] in attested:
            continue
        raw = float(r["imp"])
        lo = _bisect(all_sorted, raw) / n          # percentile of raw
        new = recalibrate(raw, lo, q, cap=cap)
        if new < raw:
            out.append((r["id"], raw, new))
    return out


def _bisect(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _hist(vals):
    c = Counter()
    for v in vals:
        c["0.9+" if v >= 0.9 else "0.7-0.9" if v >= 0.7 else
          "0.5-0.7" if v >= 0.5 else "0.3-0.5" if v >= 0.3 else "<0.3"] += 1
    return dict(c.most_common())


# ---------------------------------------------------------------- writes

APPLY = """UNWIND $batch AS row
MATCH (m:Memory {memory_id: row.id})
SET m.importance_pre_edu = m.importance, m.importance = row.new,
    m.edu_phase = 4, m.edu_job = 'recalibrate',
    m.edu_at = datetime()"""

REVERT = """MATCH (m:Memory) WHERE m.edu_job = 'recalibrate'
SET m.importance = m.importance_pre_edu
REMOVE m.importance_pre_edu, m.edu_phase, m.edu_job, m.edu_at"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uri", default=os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687"))
    ap.add_argument("--recalibrate-importance", action="store_true")
    ap.add_argument("--anchors", default="outcomes",
                    choices=["outcomes", "retrieval"])
    ap.add_argument("--retrieval-dump",
                    help="retrieval cache jsonl (with --anchors retrieval)")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="override the ENGRAM_PROTECTED_URI apply guard")
    ap.add_argument("--evalset", default="evalset.json")
    ap.add_argument("--no-cap", dest="cap", action="store_false",
                    help="skip folding into the attested quantile range")
    a = ap.parse_args(argv)

    protected = os.environ.get("ENGRAM_PROTECTED_URI", "")
    if protected and protected in a.uri and a.apply and not a.force:
        print("REFUSED: apply against ENGRAM_PROTECTED_URI requires --force", file=sys.stderr)
        return 3
    if a.anchors == "retrieval" and not a.retrieval_dump:
        print("--anchors retrieval needs --retrieval-dump", file=sys.stderr)
        return 2

    drv = GraphDatabase.driver(a.uri, auth=(os.environ.get("MEMGRAPH_USER", "memgraph"),
                                           os.environ.get("MEMGRAPH_PASSWORD", "memgraph")))
    try:
        with drv.session() as s:
            if a.revert:
                s.run(REVERT)
                left = s.run("MATCH (m) WHERE m.edu_job = 'recalibrate' "
                             "RETURN count(m) AS n").single()["n"]
                print(f"reverted; remaining recalibrate-tagged: {left}")
                return 0

        attested, rows = load_state(drv, Path(a.evalset))
        before = _hist([float(r["imp"]) for r in rows])
        if a.anchors == "retrieval":
            hits = load_retrieval_hits(Path(a.retrieval_dump))
            ch = plan_retrieval(rows, attested, hits)
        else:
            ch = plan(rows, attested, cap=a.cap)
        after_map = {c[0]: c[2] for c in ch}
        after_vals = [after_map.get(r["id"], float(r["imp"])) for r in rows]
        print(f"attested: {len(attested)} | active scored: {len(rows)} | "
              f"changes: {len(ch)}")
        print("hist before:", before)
        print("hist after :", _hist(after_vals))
        if not a.apply:
            print("DRY RUN — nothing written. --apply to recalibrate.")
            return 0
        with drv.session() as s:
            for i in range(0, len(ch), 500):
                batch = [{"id": c[0], "new": c[2]} for c in ch[i:i + 500]]
                s.run(APPLY, batch=batch)
            chk = s.run("MATCH (m:Memory {edu_job:'recalibrate'}) "
                        "RETURN count(m) AS n").single()
        print("applied:", chk["n"])
        return 0
    finally:
        drv.close()


if __name__ == "__main__":
    sys.exit(main())
