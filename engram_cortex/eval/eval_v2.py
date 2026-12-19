"""Evalset v2 builder — slices that a typed chain graph and a wisdom tier can move.

v1's exam was blind to the experience graph (multi_hop rode document-corpus
NEXT edges) and scored abstention on an absolute threshold. v2 fixes both
and adds spine visibility:

  single_hop     60  experience-tier records (not document chunks)
  multi_hop_exp  60  gold is the far end of a REAL >=2-edge typed path
                     (edu_phase 2 causal/consolidation edges), plus spine
                     sibling paths member->wisdom<-member
  spine          30  query a member, gold = the Wisdom record it was
                     consolidated into
  temporal       30  SUPERSEDES pairs: current must outrank superseded
  abstention     70  nonsense probes, scored by margin rule in harness.py

Unreachability is asserted EMPIRICALLY, not wished: build candidates ->
--filter with a retrieval dump of the candidates -> questions whose gold
already surfaces in top-50 from query text alone are dropped.

    python -m engram_cortex.eval.eval_v2 --build --out evalset_v2_candidates.json
    python -m engram_cortex.eval.eval_v2 --filter evalset_v2_candidates.json \
        --dump retrieval_v2cand.jsonl --out evalset_v2.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from .common import connect, run_ro
from .harness import (STOPWORDS, abstention_query, build_df, digest,
                      mid_document, tokenize)

EXPERIENCE_TYPES = ("insight", "execution", "solution", "breakthrough",
                    "milestone", "session", "operational", "decision", "general")
RNG_SEED = 20261206
# Optional gold cutoff: when evaluating against a frozen snapshot, set
# ENGRAM_EVAL_GOLD_CUTOFF to an ISO timestamp so golds created after the
# snapshot are not sampled. Empty (default) = no cutoff.
GOLD_CREATED_BEFORE = os.environ.get("ENGRAM_EVAL_GOLD_CUTOFF", "")


def _gold_safe(where: str) -> str:
    return (where + " AND coalesce(n.created_at, n.timestamp, '') < $cut")


def _rows_content(drv, ids: list[str]) -> dict[str, str]:
    out = {}
    for chunk in [ids[i:i + 400] for i in range(0, len(ids), 400)]:
        for r in run_ro(drv,
                        "UNWIND $ids AS mid MATCH (n:Memory {memory_id: mid}) "
                        "RETURN n.memory_id AS id, n.content AS c", ids=chunk):
            if r["c"]:
                out[r["id"]] = r["c"]
    return out


def pick_single_hop(drv, rng, want, df):
    rows = run_ro(drv,
        f"MATCH (n:Memory) WHERE n.memory_type IN {list(EXPERIENCE_TYPES)} "
        "AND n.content IS NOT NULL AND size(n.content) > 200 "
        "AND ($cut = '' OR coalesce(n.created_at, n.timestamp, '') < $cut) "
        "RETURN n.memory_id AS id, substring(n.content, 1, 3000) AS c "
        "ORDER BY rand() LIMIT $lim", lim=want * 4, cut=GOLD_CREATED_BEFORE)
    rows = [r for r in rows if r["id"]]
    rng.shuffle(rows)
    out = []
    for r in rows[:want]:
        q = digest(r["c"], df, rng)
        if len(q.split()) >= 3:
            out.append({"slice": "single_hop", "query": q, "gold_id": r["id"]})
    return out


def pick_multi_hop_exp(drv, rng, want, df):
    """Real >=2-edge typed paths. Two sources, mixed:
    (a) directed chains a->b->c over edu_phase=2 edges (causal family)
    (b) spine siblings a -> wisdom <- b (CONSOLIDATED_INTO pairs)
    """
    chains = run_ro(drv, """
        MATCH (a)-[e1]->(b)-[e2]->(c)
        WHERE e1.edu_phase = 2 AND e2.edu_phase = 2 AND a <> c
          AND a.content IS NOT NULL AND c.content IS NOT NULL
        RETURN a.memory_id AS a, c.memory_id AS c,
               type(e1) AS r1, type(e2) AS r2
        LIMIT 2000""")
    sibling = run_ro(drv, """
        MATCH (m1)-[r1:CONSOLIDATED_INTO]->(w)-[r2:CONSOLIDATED_INTO]-(m2)
        WHERE r1.edu_phase = 3 AND r2.edu_phase = 3 AND m1 <> m2
          AND m1.content IS NOT NULL AND m2.content IS NOT NULL
        RETURN m1.memory_id AS a, m2.memory_id AS c,
               'CONSOLIDATED_INTO' AS r1, 'CONSOLIDATED_INTO' AS r2
        LIMIT 2000""")
    rng.shuffle(chains)
    rng.shuffle(sibling)
    take_c = chains[: want * 2]
    take_s = sibling[: want * 4]
    pool = [(r, "causal") for r in take_c] + [(r, "spine_pair") for r in take_s]
    rng.shuffle(pool)
    out, used = [], set()
    by_rel = {"causal": [], "spine_pair": []}
    for r, kind in pool:
        by_rel[kind].append(r)
    contents = _rows_content(drv, [r["a"] for group in by_rel.values() for r in group])
    for group, kind in ((by_rel["causal"], "causal"), (by_rel["spine_pair"], "spine_pair")):
        for r in group:
            if len(out) >= want:
                break
            if r["a"] in used or r["c"] in used or r["a"] not in contents:
                continue
            q = digest(contents[r["a"]], df, rng)
            if len(q.split()) < 3:
                continue
            out.append({"slice": "multi_hop_exp", "query": q, "gold_id": r["c"],
                        "hop_from": r["a"], "path": [r["r1"], r["r2"]], "kind": kind})
            used.add(r["a"])
            used.add(r["c"])
    return out


def pick_spine(drv, rng, want, df):
    rows = run_ro(drv, """
        MATCH (m)-[r:CONSOLIDATED_INTO]->(w)
        WHERE r.edu_phase = 3 AND m.content IS NOT NULL AND w.content IS NOT NULL
        RETURN m.memory_id AS m, w.memory_id AS w,
               substring(m.content, 1, 3000) AS mc
        LIMIT 4000""")
    rng.shuffle(rows)
    out, used_w = [], set()
    for r in rows:
        if len(out) >= want or r["w"] in used_w or not r["m"]:
            continue
        q = digest(r["mc"], df, rng)
        if len(q.split()) < 3:
            continue
        out.append({"slice": "spine", "query": q, "gold_id": r["w"], "hop_from": r["m"]})
        used_w.add(r["w"])
    return out


def pick_temporal(drv, rng, want, df):
    rows = run_ro(drv, """
        MATCH (old)-[e:SUPERSEDES]->(new)
        WHERE e.edu_phase = 2 AND new.content IS NOT NULL
        RETURN old.memory_id AS o, new.memory_id AS n,
               substring(old.content, 1, 3000) AS oc
        LIMIT 800""")
    rng.shuffle(rows)
    out, used = [], set()
    for r in rows:
        if len(out) >= want or r["n"] in used or not r["o"]:
            continue
        q = digest(r["oc"], df, rng)
        if len(q.split()) < 3:
            continue
        out.append({"slice": "temporal", "query": q, "gold_id": r["n"], "paired_id": r["o"]})
        used.add(r["n"])
    return out


def pick_abstention(drv, rng, want, df):
    return [{"slice": "abstention", "query": abstention_query(df, rng),
             "gold_id": None} for _ in range(want)]


TARGETS = {"single_hop": 60, "multi_hop_exp": 60, "spine": 30,
           "temporal": 30, "abstention": 70}


def build(uri: str | None) -> dict:
    rng = random.Random(RNG_SEED)
    drv = connect(uri)
    try:
        df_rows = run_ro(drv, "MATCH (n:Memory) WHERE n.content IS NOT NULL "
                              "RETURN substring(n.content, 1, 2000) AS t")
        df = build_df([r["t"] for r in df_rows if r["t"]])
        qs: list[dict] = []
        qs += pick_single_hop(drv, rng, TARGETS["single_hop"], df)
        qs += pick_multi_hop_exp(drv, rng, TARGETS["multi_hop_exp"], df)
        qs += pick_spine(drv, rng, TARGETS["spine"], df)
        qs += pick_temporal(drv, rng, TARGETS["temporal"], df)
        qs += pick_abstention(drv, rng, TARGETS["abstention"], df)
        for i, q in enumerate(qs):
            q["qid"] = f"v2q{i + 1:03d}"
        from collections import Counter as C
        return {"version": 2, "built_at": datetime.now(timezone.utc).isoformat(),
                "filter": "candidates", "uri": uri or "bolt://localhost:7687",
                "slices": dict(C(q["slice"] for q in qs)),
                "questions": qs}
    finally:
        drv.close()


def apply_filter(cand_path: Path, dump_path: Path, out_path: Path) -> int:
    """Slice-aware evidence filter over a candidate retrieval dump:

    - multi_hop_exp / spine: KEEP only if gold is ABSENT from top-50 by text
      alone (the slice's whole point is association-only reachability).
    - single_hop: KEEP ALL candidates with evidence — recall slice measured,
      NEVER conditioned on reachability (conditioning on the same dump used
      for scoring manufactures a 100.0 ceiling; v1 semantics = sample then
      measure).
    - temporal / abstention: keep all with evidence.
    Questions with no retrieval evidence are dropped (unscoreable).
    """
    cand = json.load(open(cand_path))
    retrievals = {}
    for line in open(dump_path):
        if not line.strip():
            continue
        rec = json.loads(line)
        retrievals[rec["qid"]] = [it.get("memory_id") or it.get("id")
                                  for it in (rec.get("results") or [])[:50]]
    kept, dropped = [], {"multi_hop_exp": 0, "spine": 0, "single_hop": 0,
                         "temporal": 0}
    for q in cand["questions"]:
        sl = q["slice"]
        got = retrievals.get(q["qid"])
        if got is None and sl != "abstention":
            dropped[sl] = dropped.get(sl, 0) + 1   # no evidence -> unscoreable
            continue
        if sl == "single_hop":
            kept.append(q)
            continue
        if sl in ("multi_hop_exp", "spine") and q["gold_id"] in got:
            dropped[sl] += 1          # reachable by text -> not association-only
            continue
        kept.append(q)
    from collections import Counter as C
    out = {"version": 2, "built_at": cand["built_at"], "filtered_at":
           datetime.now(timezone.utc).isoformat(), "filter": "unreachability-top50",
           "slices": dict(C(q["slice"] for q in kept)),
           "dropped_reachable": dropped, "questions": kept}
    out_path.write_text(json.dumps(out, indent=1))
    n_mhe = out["slices"].get("multi_hop_exp", 0)
    print(json.dumps({"kept": out["slices"], "dropped": dropped,
                      "multi_hop_exp_kept": n_mhe}, indent=1))
    print(f"written: {out_path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--filter", metavar="CANDIDATES")
    ap.add_argument("--dump", metavar="RETRIEVAL_JSONL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--uri", default=None)
    args = ap.parse_args(argv)
    if args.build:
        out = build(args.uri)
        Path(args.out).write_text(json.dumps(out, indent=1))
        print(json.dumps(out["slices"], indent=1))
        print(f"candidates written: {args.out}")
        return 0
    if args.filter:
        if not args.dump:
            print("REFUSED: --filter needs --dump", file=sys.stderr)
            return 2
        return apply_filter(Path(args.filter), Path(args.dump), Path(args.out))
    print("pick --build or --filter", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
