"""Eval harness for engram-cortex hybrid recall.

Builds a graded recall test from the corpus itself (single_hop / multi_hop /
temporal / abstention slices) and scores the REAL retrieval path by spawning
the engram-cortex MCP server over stdio and calling hybrid_search_memories.

Scoring is deterministic: a question passes iff its gold memory_id lands in the
ranked top-k; abstention probes pass iff nothing clears the score threshold
(or the margin rule for evalset v2); temporal probes pass iff the superseding
node outranks the superseded one.

Usage:
    python -m engram_cortex.eval.harness --build --n 200 --out evalset.json
    python -m engram_cortex.eval.harness --score --evalset evalset.json \
        --out baseline.json [--quarantine-mode simulated]
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .common import connect, run_ro

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_MODULE = "engram_cortex.server"
CALL_TIMEOUT = 120.0
RETRIES = 2

# ---------------------------------------------------------------------------
# Pure text logic
# ---------------------------------------------------------------------------

STOPWORDS = frozenset("""
a an and are as at be been but by for from had has have he her his i if in is it
its me my not of on or our she so that the their them then there these they this
those to too us was we were what when where which who whom why with you your
about after before between because both each few more most other some such only
own same than very can will just don should now also one two three get got make
made use used using via per etc no nor too s t don o y re ve ll d m q
""".split())

_TOKEN_RE = re.compile(r"[a-z][a-z0-9_\-\.]{2,}|[0-9][a-z0-9_\-\.]{2,}")
_NONSENSE_BASES = [
    "zibble", "quax", "flurb", "mivock", "trandil", "snivex", "ploomb", "garvel",
    "thrumpx", "kellico", "vorpt", "nimmul", "oscarth", "blik", "drend", "wampul",
    "jinxel", "crob", "elmvik", "pudzik", "snavel", "torquill", "umbrix", "vrokk",
    "yemm", "zantick", "ziploof", "znax", "brumal", "chelfin", "clot", "dabrick",
    "droven", "elthrick", "ferrix", "fuzzle", "glast", "gormwick", "grunth",
    "haxil", "hibbock", "illvik", "jarnt", "jovvin", "kaddix", "kezzle", "kribble",
    "lannock", "librick", "ludvane", "marvik", "melzick", "morpwood", "nackle",
    "nibberth", "nidwark", "norrick", "ovvin", "pellum", "plock", "quendral",
    "quibber", "randwick", "reevin", "rothwick", "sabrick", "selmick", "sneddle",
    "snurvick", "spandexia", "stennick", "strobb", "tambrix", "tempickle",
    "threll", "tibbrix", "tordle", "trampkin", "trovane", "tudbrick", "umbrath",
    "unevik", "upplewick", "vaccomb", "vallrick", "velthorn", "vennwick",
    "viccob", "vimberly", "vothwick", "wammick", "weelthorp", "wibberly",
    "wombrick", "xuvel", "yammick", "yelthorp", "yombrick", "zanthwick", "zibberth",
]


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def build_df(docs: list[str], per_doc_cap: int = 2000) -> Counter:
    """Document frequency per token, computed on head-truncated text."""
    df: Counter = Counter()
    for d in docs:
        df.update(set(tokenize(d[:per_doc_cap])))
    return df


def mid_document(text: str, frac: float = 0.35) -> str:
    """Slice starting `frac` into the document — avoids giving away head/title terms."""
    t = text[:4000]
    start = int(len(t) * frac)
    return t[start:]


def digest(text: str, df: Counter, rng: random.Random,
           n_anchor: int = 2, n_rare: int = 8,
           rare_max_df: int = 20, anchor_max_df: int = 400,
           min_df: int = 1) -> str:
    """Keyword-digest query: a couple of moderately-common anchors + rare terms.

    Deliberately not a verbatim excerpt: exact-phrase search would trivially
    hit, making the baseline meaningless. Order follows the document so the
    query still reads topically.
    """
    toks = [t for t in tokenize(mid_document(text)) if df.get(t, 0) >= min_df]
    rare = []
    seen = set()
    for t in toks:
        c = df.get(t, 0)
        if c <= rare_max_df and t not in seen:
            seen.add(t)
            rare.append(t)
    rng.shuffle(rare)
    picks = rare[:n_rare]
    anchors = [t for t in toks if rare_max_df < df.get(t, 0) <= anchor_max_df]
    rng.shuffle(anchors)
    picks = anchors[:n_anchor] + picks
    if len(picks) < 3:  # degenerate doc: fall back to head terms
        head = [t for t in tokenize(text[:600]) if df.get(t, 0) >= min_df]
        picks = head[:8]
    return " ".join(dict.fromkeys(picks))


def abstention_query(df: Counter, rng: random.Random, n_tokens: int = 4) -> str:
    """Nonsense phrase whose every token appears in no document."""
    while True:
        toks = rng.sample(_NONSENSE_BASES, n_tokens)
        toks = [t + (rng.choice(["", "ing", "ed", "s"]) if rng.random() < 0.4 else "")
                for t in toks]
        if not any(df.get(t, 0) for t in toks):
            return " ".join(dict.fromkeys(toks))


def is_quarantined(item: dict) -> bool:
    """Simulated Phase 1 quarantine predicate (post-retrieval filter)."""
    return item.get("memory_type") == "document_chunk" or bool(item.get("quarantined"))


# ---------------------------------------------------------------------------
# Scoring (pure; retrievals are parsed MCP result items)
# ---------------------------------------------------------------------------

def rank_of(items: list[dict], gold_id: str) -> int | None:
    for i, it in enumerate(items):
        if it.get("memory_id") == gold_id:
            return i
    return None


def spike_ratio(items: list[dict]) -> float | None:
    """(top1-top5)/top1 — the abstention margin rule: nonsense queries
    produce flat score profiles, real queries a spike. None when unscoreable."""
    scores = [it.get("final_score") for it in items[:5]
              if it.get("final_score") is not None]
    if not scores:
        return None
    t1 = scores[0]
    if t1 <= 0:
        return 1.0
    t5 = scores[4] if len(scores) >= 5 else scores[-1]
    return (t1 - t5) / t1


def score_question(q: dict, items: list[dict], cutoff: int, threshold: float,
                   abstention_mode: str = "legacy") -> float | None:
    """Slice-appropriate binary verdict in {0.0, 1.0}; None if unscoreable."""
    top = items[:cutoff]
    slice_ = q["slice"]
    if slice_ == "abstention":
        if not items:
            return 1.0
        best = items[0].get("final_score")
        if abstention_mode == "margin":
            # correct abstain: flat spike (ratio < 0.15) OR low top-1 (< threshold)
            sr = spike_ratio(items)
            if sr is None or best is None:
                return 1.0
            return 1.0 if (sr < 0.15 or best < threshold) else 0.0
        return 1.0 if best is not None and best < threshold else 0.0
    gold = q["gold_id"]
    gr = rank_of(top, gold)
    if slice_ in ("single_hop", "multi_hop", "multi_hop_exp", "spine"):
        return 1.0 if gr is not None else 0.0
    if slice_ == "temporal":
        if gr is None:
            return 0.0
        pr = rank_of(top, q["paired_id"])
        return 1.0 if pr is None or gr < pr else 0.0
    raise ValueError(f"unknown slice {slice_!r}")


def mrr(items: list[dict], gold_id: str, cutoff: int) -> float:
    r = rank_of(items[:cutoff], gold_id)
    return 1.0 / (r + 1) if r is not None else 0.0


def summarize(questions: list[dict], verdicts: dict[str, float | None],
              mrrs: dict[str, float]) -> tuple[float, dict]:
    slices: dict[str, list] = {}
    for q in questions:
        v = verdicts[q["qid"]]
        if v is not None:
            slices.setdefault(q["slice"], []).append(v)
    slice_scores = {k: round(100.0 * sum(vs) / len(vs), 1) for k, vs in slices.items()}
    total = sum(len(v) for v in slices.values())
    overall = round(sum(sum(v) for v in slices.values()) * 100.0 / total, 1) if total else 0.0
    return overall, slice_scores


def apply_mode(items: list[dict], mode: str) -> list[dict]:
    if mode == "raw":
        return items
    if mode == "simulated":
        return [it for it in items if not is_quarantined(it)]
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# Build: graph sampling (read-only)
# ---------------------------------------------------------------------------

def fetch_df_table(drv) -> Counter:
    rows = run_ro(drv,
                  "MATCH (n:Memory) WHERE n.content IS NOT NULL "
                  "RETURN substring(n.content, 1, 2000) AS t")
    return build_df([r["t"] for r in rows if r["t"]])


def _fetch_props(drv, node_ids: list[int]) -> dict[int, dict]:
    """Batch-fetch capped properties for internal ids. Two-phase to avoid
    materializing whole (possibly 100 KB) session contents in ORDER BY."""
    out: dict[int, dict] = {}
    q = """
UNWIND $ids AS i
MATCH (n) WHERE id(n) = i
RETURN i AS i, n.memory_id AS id, n.memory_type AS mt,
       substring(coalesce(n.content, ''), 1, 4200) AS text
"""
    for chunk in [node_ids[j:j + 500] for j in range(0, len(node_ids), 500)]:
        for r in run_ro(drv, q, ids=chunk):
            out[r["i"]] = r
    return out


def sample_single(drv, k: int, rng: random.Random) -> list[dict]:
    rows = run_ro(drv, """
MATCH (n:Memory)
WHERE n.memory_type IS NOT NULL AND n.memory_type <> 'document_chunk'
  AND n.content IS NOT NULL AND n.memory_id IS NOT NULL
WITH id(n) AS i, rand() AS r ORDER BY r LIMIT $k
RETURN i
""", k=k)
    props = _fetch_props(drv, [r["i"] for r in rows])
    return [p for p in props.values() if p["text"] and len(p["text"]) > 200]


def _next_edges(drv) -> list[tuple[int, int]]:
    rows = run_ro(drv, """
MATCH (a)-[e:NEXT]->(b)
WHERE a.memory_type <> 'document_chunk' AND b.memory_type <> 'document_chunk'
  AND a.memory_id IS NOT NULL AND b.memory_id IS NOT NULL
RETURN id(a) AS a, id(b) AS b
""")
    return [(r["a"], r["b"]) for r in rows]


def sample_multi(drv, k: int, hops: int, rng: random.Random,
                 edges: list[tuple[int, int]]) -> list[dict]:
    """Random walks over the NEXT edge set (in Python) — cheap, no fat ORDER BY."""
    out_edges: dict[int, list[int]] = {}
    for a, b in edges:
        if a != b:
            out_edges.setdefault(a, []).append(b)
    if not out_edges:
        return []
    starts = [a for a in out_edges if rng.random() < 0.3] or list(out_edges)
    picks: list[tuple[int, ...]] = []
    seen_pairs = set()
    for _ in range(k * 8):
        if len(picks) >= k * 4:
            break
        a = rng.choice(starts)
        b = rng.choice(out_edges[a])
        if hops == 1:
            if (a, b) in seen_pairs:
                continue
            seen_pairs.add((a, b))
            picks.append((a, b))
        else:
            nxt = out_edges.get(b)
            if not nxt:
                continue
            c = rng.choice(nxt)
            if c == a or (a, c) in seen_pairs:
                continue
            seen_pairs.add((a, c))
            picks.append((a, c))
    ids = sorted({i for p in picks for i in p})
    props = _fetch_props(drv, ids)
    out = []
    for a, g in picks:
        qa, qg = props.get(a), props.get(g)
        if (qa and qg and qa["text"] and qg["text"]
                and len(qa["text"]) > 200 and len(qg["text"]) > 200):
            out.append({"qid": qa["id"], "qtext": qa["text"],
                        "gid": qg["id"], "gmt": qg["mt"]})
    return out


def sample_temporal(drv, k: int) -> list[dict]:
    rows = run_ro(drv, """
MATCH (a)-[e:SUPERSEDES]->(b)
WHERE a.content IS NOT NULL AND b.content IS NOT NULL
  AND a.memory_id IS NOT NULL AND b.memory_id IS NOT NULL
RETURN id(a) AS new_i, id(b) AS old_i LIMIT $k
""", k=k)
    ids = sorted({r["new_i"] for r in rows} | {r["old_i"] for r in rows})
    props = _fetch_props(drv, ids)
    out = []
    for r in rows:
        na, ob = props.get(r["new_i"]), props.get(r["old_i"])
        if na and ob and na["id"] and ob["id"] and na["text"] and ob["text"]:
            out.append({"new_id": na["id"], "old_id": ob["id"], "qtext": ob["text"]})
    return out


def build_questions(drv, n: int, rng: random.Random) -> dict:
    """Assemble the eval set. Slice proportions fixed at 37.5/25/12.5/25 % of n."""
    n_sh = int(n * 0.375)
    n_mh = int(n * 0.25)          # half direct, half 2-chain
    n_tp = int(n * 0.125)
    n_ab = n - n_sh - n_mh - n_tp
    print(f"scanning corpus for document-frequency table ...", file=sys.stderr)
    df = fetch_df_table(drv)
    print(f"df table: {len(df)} distinct tokens", file=sys.stderr)

    questions: list[dict] = []

    def add(slice_: str, query: str, gold: str | None, **extra) -> None:
        if not query or len(query.split()) < 3:
            return
        questions.append({
            "qid": f"q{len(questions) + 1:03d}", "slice": slice_, "query": query,
            "gold_id": gold, **extra,
        })

    print(f"building single_hop ({n_sh}) ...", file=sys.stderr)
    for row in sample_single(drv, n_sh * 2, rng):
        if sum(1 for q in questions if q["slice"] == "single_hop") >= n_sh:
            break
        add("single_hop", digest(row["text"], df, rng), row["id"],
            gold_memory_type=row["mt"])

    print(f"building multi_hop direct + chain ({n_mh // 2}+{n_mh - n_mh // 2}) ...",
          file=sys.stderr)
    edges = _next_edges(drv)
    print(f"NEXT edges (chunk-free): {len(edges)}", file=sys.stderr)
    have_direct = have_chain = 0
    for row in sample_multi(drv, n_mh, 1, rng, edges):
        if have_direct >= n_mh // 2 or any(q["gold_id"] == row["gid"] for q in questions):
            continue
        d = digest(row["qtext"], df, rng)
        if d:
            add("multi_hop", d, row["gid"], hop_style="direct", gold_memory_type=row["gmt"])
            have_direct += 1
    for row in sample_multi(drv, n_mh, 2, rng, edges):
        if have_chain >= n_mh - n_mh // 2:
            break
        if any(q["gold_id"] == row["gid"] for q in questions):
            continue
        d = digest(row["qtext"], df, rng)
        if d:
            add("multi_hop", d, row["gid"], hop_style="chain", gold_memory_type=row["gmt"])
            have_chain += 1

    print(f"building temporal ({n_tp}) ...", file=sys.stderr)
    have_tp = 0
    for row in sample_temporal(drv, n_tp * 2):
        if have_tp >= n_tp:
            break
        d = digest(row["qtext"], df, rng)  # query from the OLD (superseded) text
        if d:
            add("temporal", d, row["new_id"], paired_id=row["old_id"],
                note="query derived from superseded node; gold must outrank it")
            have_tp += 1

    print(f"building abstention ({n_ab}) ...", file=sys.stderr)
    for _ in range(n_ab):
        add("abstention", abstention_query(df, rng), None)

    slices = Counter(q["slice"] for q in questions)
    return {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "n_questions": len(questions),
        "slices": dict(slices),
        "target": {"single_hop": n_sh, "multi_hop": n_mh, "temporal": n_tp, "abstention": n_ab},
        "df_tokens": len(df),
        "rng_seed": rng.seed if hasattr(rng, "seed") else None,
        "questions": questions,
    }


def gold_review_md(evalset: dict, texts: dict[str, str] | None = None,
                   per_slice: int = 10) -> str:
    texts = texts or {}
    lines = ["# Gold-answer review — engram-cortex evalset",
             "",
             "Gate: >= 30 pairs reviewed; mark ACCEPT/REJECT per question.",
             "NOTE: queries are keyword digests from the corpus itself (not paraphrases) —",
             "you are checking that the gold node is the *right answer* to the query, not",
             "that a human would phrase it this way.", ""]
    counts: Counter = Counter()
    for q in evalset["questions"]:
        if counts[q["slice"]] >= per_slice:
            continue
        counts[q["slice"]] += 1
        gold = q.get("gold_id")
        excerpt = (texts.get(gold) or "")[:320].replace("\n", " ")
        lines += [f"## {q['qid']} [{q['slice']}]",
                  f"- query: `{q['query']}`",
                  f"- gold: `{gold}`" +
                  (f" (paired/older: `{q['paired_id']}`)" if q.get("paired_id") else ""),
                  (f"- gold excerpt: {excerpt}" if excerpt else "- gold excerpt: (n/a)"),
                  "- verdict: [ ] accept  [ ] reject", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Score: spawn the real MCP server, call hybrid_search_memories
# ---------------------------------------------------------------------------

def fetch_texts(drv, memory_ids: list[str]) -> dict[str, str]:
    """Gold-node excerpts for the human review file."""
    out: dict[str, str] = {}
    q = """
UNWIND $ids AS mid
MATCH (n:Memory {memory_id: mid})
RETURN mid AS mid, substring(coalesce(n.content, ''), 1, 700) AS t
"""
    for chunk in [memory_ids[j:j + 200] for j in range(0, len(memory_ids), 200)]:
        for r in run_ro(drv, q, ids=chunk):
            out[r["mid"]] = r["t"]
    return out


SERVER_PYTHON = os.environ.get("ENGRAM_SERVER_PYTHON", sys.executable)


def mcp_env(uri: str | None = None) -> dict:
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    extra = env.get("PYTHONPATH", "")
    parts = [str(REPO_ROOT)]
    if extra:
        parts.append(extra)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    bolt = uri or env.get("MEMGRAPH_URI", "bolt://localhost:7687")
    env["MEMGRAPH_URI"] = bolt
    env["KAFKA_ENABLED"] = "false"
    env["ENGRAM_MEMORY_SOURCE"] = "eval-harness"
    if "ENGRAM_BM25_CACHE_DIR" not in env:
        # keep the eval server's BM25 cache separate from any shared cache
        env["ENGRAM_BM25_CACHE_DIR"] = str(REPO_ROOT / ".cache/bm25_cache_eval")
    return env


async def retrieve_all(questions: list[dict], top_k: int, cache_path: Path | None,
                       use_cache: bool, uri: str | None = None) -> dict[str, list[dict]]:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    cached: dict[str, list[dict]] = {}
    if use_cache and cache_path and cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["qid"]] = rec["results"]
        print(f"cache hit: {len(cached)}/{len(questions)} questions", file=sys.stderr)

    todo = [q for q in questions if q["qid"] not in cached]
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)

    if todo:
        params = StdioServerParameters(
            command=SERVER_PYTHON, args=["-m", SERVER_MODULE], env=mcp_env(uri))
        fh = cache_path.open("a") if cache_path else None
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    for i, q in enumerate(todo, 1):
                        results = None
                        for attempt in range(RETRIES + 1):
                            try:
                                res = await asyncio.wait_for(
                                    session.call_tool("hybrid_search_memories", {
                                        "query": q["query"], "top_k": top_k,
                                        "detail_level": "summary"}),
                                    timeout=CALL_TIMEOUT)
                                payload = json.loads(res.content[0].text)
                                inner = payload.get("result", payload)
                                if isinstance(inner, str):
                                    inner = json.loads(inner)
                                results = inner.get("results") or []
                                break
                            except Exception as e:  # noqa: BLE001 — record, retry, then empty
                                print(f"  {q['qid']} attempt {attempt + 1} failed: {e}",
                                      file=sys.stderr)
                                await asyncio.sleep(2)
                        results = results if results is not None else []
                        cached[q["qid"]] = results
                        if fh:
                            fh.write(json.dumps({"qid": q["qid"], "results": results}) + "\n")
                            fh.flush()
                        if i % 25 == 0 or i == len(todo):
                            print(f"retrieved {i}/{len(todo)}", file=sys.stderr)
        finally:
            if fh:
                fh.close()
    return cached


def score_evalset(evalset: dict, retrievals: dict[str, list[dict]], mode: str,
                  cutoff: int, threshold: float, uri: str,
                  abstention_mode: str = "legacy") -> dict:
    verdicts: dict[str, float | None] = {}
    mrrs: dict[str, float] = {}
    ns_margins, rs_margins = [], []
    for q in evalset["questions"]:
        items = apply_mode(retrievals.get(q["qid"], []), mode)
        verdicts[q["qid"]] = score_question(q, items, cutoff, threshold,
                                            abstention_mode=abstention_mode)
        if q["slice"] in ("single_hop", "multi_hop", "multi_hop_exp", "spine",
                          "temporal") and q.get("gold_id"):
            mrrs[q["qid"]] = mrr(items, q["gold_id"], cutoff)
        else:
            mrrs[q["qid"]] = 0.0
        sr = spike_ratio(items) if abstention_mode == "margin" else None
        if sr is not None:
            (ns_margins if q["slice"] == "abstention" else rs_margins).append(sr)
    overall, slice_scores = summarize(evalset["questions"], verdicts, mrrs)
    mean_mrr = round(sum(mrrs.values()) / len(mrrs), 3) if mrrs else 0.0
    med = lambda xs: round(sorted(xs)[len(xs) // 2], 4) if xs else None  # noqa: E731
    separation = None
    if ns_margins or rs_margins:
        ns, rs = med(ns_margins), med(rs_margins)
        separation = {"median_spike_nonsense": ns, "median_spike_real": rs,
                      "direction_ok": (ns is not None and rs is not None and ns < rs)}
    return {
        "scored_at": datetime.now(timezone.utc).isoformat(),
        "evalset_built_at": evalset.get("built_at"),
        "evalset_sha": evalset.get("_sha"),
        "evalset_version": evalset.get("version", 1),
        "abstention_mode": abstention_mode,
        "separation": separation,
        "quarantine_mode": mode,
        "cutoff": cutoff,
        "abstain_threshold": threshold,
        "uri": uri,
        "n_questions": evalset.get("n_questions", len(evalset["questions"])),
        "slices": evalset["slices"],
        "overall": overall,
        "slice_scores": slice_scores,
        "mean_mrr": mean_mrr,
        "per_question": [
            {"qid": q["qid"], "slice": q["slice"],
             "verdict": verdicts[q["qid"]], "mrr": round(mrrs[q["qid"]], 3),
             "n_results": len(apply_mode(retrievals.get(q["qid"], []), mode))}
            for q in evalset["questions"]
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--evalset", default="evalset.json")
    ap.add_argument("--quarantine-mode", choices=["raw", "simulated"], default="raw")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--cutoff", type=int, default=10)
    ap.add_argument("--abstain-threshold", type=float, default=0.30)
    ap.add_argument("--abstention-mode", choices=["auto", "legacy", "margin"],
                    default="auto", help="auto: margin for evalset version >= 2")
    ap.add_argument("--retrieval-cache", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--gold-review", default=None)
    ap.add_argument("--uri", default=None)
    args = ap.parse_args(argv)

    if args.build:
        rng = random.Random(args.seed)
        drv = connect(args.uri)
        try:
            es = build_questions(drv, args.n, rng)
        finally:
            drv.close()
        if not args.out:
            print(json.dumps(es, indent=2))
        else:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(es, indent=2, default=str))
            sha = hashlib.sha256(out.read_bytes()).hexdigest()[:8]
            es["_sha"] = sha
            print(f"evalset.json: n_questions={es['n_questions']} slices={es['slices']}")
            print(f"evalset sha={sha} written: {out}")
            if args.gold_review:
                drv = connect(args.uri)
                try:
                    texts = fetch_texts(drv, [q["gold_id"] for q in es["questions"]
                                              if q.get("gold_id")])
                finally:
                    drv.close()
                Path(args.gold_review).write_text(gold_review_md(es, texts))
                print(f"gold review: {args.gold_review}")
        return 0

    if args.score:
        es_path = Path(args.evalset)
        es = json.loads(es_path.read_text())
        es["_sha"] = hashlib.sha256(es_path.read_bytes()).hexdigest()[:8]
        cache = Path(args.retrieval_cache) if args.retrieval_cache else \
            es_path.parent / f"retrieval_{es['_sha']}_k{args.top_k}.jsonl"
        cached = asyncio.run(retrieve_all(es["questions"], args.top_k, cache,
                                          use_cache=not args.no_cache, uri=args.uri))
        amode = args.abstention_mode
        if amode == "auto":
            amode = "margin" if es.get("version", 1) >= 2 else "legacy"
        report = score_evalset(es, cached, args.quarantine_mode, args.cutoff,
                               args.abstain_threshold, args.uri or "default",
                               abstention_mode=amode)
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=2))
        print(f"baseline: overall={report['overall']} slice_scores={report['slice_scores']} "
              f"mean_mrr={report['mean_mrr']} mode={report['quarantine_mode']}")
        if args.out:
            print(f"written: {args.out}")
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
