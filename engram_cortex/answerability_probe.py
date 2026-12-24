"""Engram answerability probes (flywheel drain side).

Three legs per enqueued engram, all via your OpenAI-compatible endpoint
(LLM_URL) and your own search engine — nothing else:

  question    one evidence-anchored question auto-generated from the record
  leak        the model sees ONLY the question, never the record. If it can
              still recover the key facts from prior knowledge, the engram
              is generic knowledge, not experience.
  recovery    EnhancedHybridSearchEngine must surface the engram within
              --top-k for its own generated question; a miss is an
              otherwise-invisible retrieval bug caught at write time.

Verdict classes: good | generic | unfindable | error. Rows append to the
answerability cache JSONL (resumable: probed ids without error are skipped
unless --reprobe). The cache accumulates exactly the supervision substrate
a dedicated engram writer (SFT / GRPO) trains on — reward harvested as a
byproduct of ordinary use, method per the MemoraX W1 technical report
(arXiv:2612.37536, section 5.2.1).

Usage:
  engram-answerability --drain                     # consume the write queue
  engram-answerability --since-days 7              # sweep recent engrams
  engram-answerability --ids mem_1,mem_2           # probe specific ids
  python -m engram_cortex.answerability_probe --drain --top-k 10

Exit codes: 0 ok, 2 bad args, 3 >50% of probed rows errored (LLM suspect).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .answerability import cache_path, enqueue, queue_path, read_cache_ids, read_queue
from .eval.common import connect, run_ro

GOLD_EXCERPT_CHARS = 1400
RECON_CHARS = 1500
RETRIES = 2
CLASS_LABELS = ("good", "generic", "unfindable", "error")


# ---------------------------------------------------------------------------
# pure text logic (unit-tested)
# ---------------------------------------------------------------------------

def question_prompt(content: str) -> str:
    return (
        "From this memory record, write ONE short evidence-anchored question "
        "(6-12 words, natural phrasing) that the record alone can answer — "
        "point at its key fact without stating the answer. Output ONLY the "
        "question, nothing else.\n\n"
        f"Record: {content[:GOLD_EXCERPT_CHARS]}"
    )


_INT = re.compile(r"^(who|what|when|where|why|how|which|is|are|was|were|do|does|did|"
                  r"can|could|should|would|will|any)\b", re.I)
_QSPAN = re.compile(r"[A-Z][^.?\n]{8,180}\?")


def parse_question(text: str, fallback: str) -> str:
    """Prefer a real question: an interrogative line, one ending in '?', or an
    embedded '?-span' (thinking models may restate the task first); never empty."""
    cands = []
    for line in (text or "").splitlines():
        q = line.strip().strip("\"'").strip()
        q = re.sub(r"^(?:q(?:uestion)?\s*[:.]|\*\*|[-*]\s)", "", q, flags=re.I).strip()
        q = q.strip("*").strip()
        if len(q) >= 4:
            cands.append(q)
    for q in cands:
        if q.endswith("?") and _INT.match(q):
            return q[:200]
    for q in cands:
        if q.endswith("?") or _INT.match(q):
            return q[:200]
    m = _QSPAN.search(text or "")
    if m:
        return m.group(0).strip()[:200]
    return (cands[0] if cands else (fallback or "this record"))[:120]


def recon_prompt(query: str) -> str:
    """Query-only prompt. Never receives the record's text."""
    return (
        "These keywords are an excerpt taken from one private memory record "
        "that I cannot show you. State the specific factual content that "
        "record most likely carries: entities, numbers, dates, decisions — "
        "whatever the keywords point at. Write 2-3 sentences of concrete "
        "facts, not topic description. If the keywords point at facts you "
        "know from general knowledge (well-known specs, events, people), "
        "recite them — that is the answer, do not refuse. Reply with "
        "exactly NOANSWER only if you cannot name ANY concrete fact the "
        "keywords could point at.\n\n"
        f"Keywords: {query}"
    )


def judge_prompt(query: str, gold_excerpt: str, recon: str) -> str:
    return (
        "A model tried to guess the content of a private memory record from "
        "these keyword excerpts alone, WITHOUT access to any memory system:\n\n"
        f"Keywords: {query}\n\n"
        f"It answered:\n{recon[:RECON_CHARS]}\n\n"
        "The actual record says:\n"
        f"{gold_excerpt[:GOLD_EXCERPT_CHARS]}\n\n"
        "Verdict rule: reply MATCH only if the model's answer captures the "
        "record's KEY specific facts (correct entities, numbers, decisions, "
        "events — not merely the topic) well enough that this question would "
        "be answerable without any memory lookup. Generic restatement of the "
        "keywords, hedged guesses, or vague paraphrase is NO_MATCH. Reply "
        "with MATCH or NO_MATCH on the first line, then one short sentence "
        "of reasoning."
    )


_NOANSWER_RE = re.compile(r"^[\s*_~]*noanswer[\s*_~.!?]*$", re.IGNORECASE)
_VERDICT_RE = re.compile(r"\b(?:no|not)[\s_\-]?(?:a[\s_\-]?)?match\b|\bmatch\b",
                         re.IGNORECASE)


def is_noanswer(text: str) -> bool:
    """Strict: the whole reply is the token. 'NOANSWER is not...' is an answer."""
    return bool(_NOANSWER_RE.match((text or "").strip()))


def parse_judge(text: str) -> str | None:
    """'MATCH' | 'NO_MATCH' | None (unparseable). First verdict token wins."""
    m = _VERDICT_RE.search(text or "")
    if not m:
        return None
    return "NO_MATCH" if m.group(0).lower().startswith("no") else "MATCH"


def decide(recon: str, verdict: str | None, error: str | None) -> tuple[bool, str]:
    """(keep, reason). Conservative: everything but a clean MATCH survives."""
    if error:
        return True, "error_kept"
    if is_noanswer(recon):
        return True, "noanswer"
    if verdict is None:
        return True, "unparseable_kept"
    return (False, "match") if verdict == "MATCH" else (True, "no_match")


def classify(rec: dict, top_k: int) -> str:
    if rec.get("error"):
        return "error"
    if not rec.get("keep", True):
        return "generic"           # prior knowledge alone recovers it
    rank = rec.get("recovery_rank")
    if rank is None or rank > top_k:
        return "unfindable"        # memory-dependent but the engine can't surface it
    return "good"


def summarize(rows: list[dict], top_k: int) -> dict:
    c = Counter(classify(r, top_k) for r in rows)
    ranks = [r["recovery_rank"] for r in rows if classify(r, top_k) == "good"]
    return {"n": len(rows), "by_status": dict(c),
            "median_rank_of_good": sorted(ranks)[len(ranks) // 2] if ranks else None}


# ---------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------

def chat(prompt: str, max_tokens: int = 400, timeout: int = 120) -> str:
    """OpenAI-compatible call via LLM_URL (package-wide convention)."""
    base = os.environ.get("LLM_URL", "http://localhost:8080/v1")
    model = os.environ.get("ENGRAM_LLM_MODEL", "local-model")
    key = os.environ.get("LLM_API_KEY", "")
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0, "max_tokens": max_tokens}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    last = None
    for _ in range(RETRIES + 1):
        try:
            req = urllib.request.Request(f"{base}/chat/completions",
                                         data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                msg = json.loads(r.read())["choices"][0]["message"]
                # some llama.cpp builds answer into reasoning_content and leave
                # content empty; the union is the model's answer
                content = (msg.get("content") or "").strip()
                return content or (msg.get("reasoning_content") or "").strip()
        except Exception as e:  # noqa: BLE001 — transport retry, then record
            last = e
            time.sleep(2)
    raise RuntimeError(f"chat call failed after {RETRIES + 1} attempts: {last}")


def fetch_rows(ids: list[str], uri: str | None) -> dict[str, dict]:
    q = ("UNWIND $ids AS mid MATCH (m:Memory {memory_id: mid}) "
         "RETURN mid AS mid, m.content AS content, m.memory_type AS mtype, "
         "coalesce(m.status, 'active') AS status, "
         "substring(coalesce(m.content, ''), 1, $cap) AS gold")
    drv = connect(uri)
    try:
        rows = {}
        for chunk in [ids[i:i + 100] for i in range(0, len(ids), 100)]:
            for r in run_ro(drv, q, ids=chunk, cap=GOLD_EXCERPT_CHARS):
                rows[r["mid"]] = r
        return rows
    finally:
        drv.close()


def recent_ids(days: int, uri: str | None) -> list[str]:
    drv = connect(uri)
    try:
        rows = run_ro(drv,
                      "MATCH (m:Memory) WITH m, coalesce(m.timestamp, m.created_at) AS ts "
                      "WHERE ts >= datetime($cut) RETURN m.memory_id AS mid ORDER BY ts DESC",
                      cut=(datetime.now(timezone.utc).replace(tzinfo=None)
                           - timedelta(days=days)).isoformat())
        return [r["mid"] for r in rows if r["mid"]]
    finally:
        drv.close()


def probe_legs(mid: str, row: dict) -> dict:
    """Question generation + leak leg. The recovery leg runs after (engine)."""
    base = {"memory_id": mid, "probed_at": datetime.now(timezone.utc).isoformat(),
            "memory_type": row.get("mtype"), "status": row.get("status")}
    try:
        question = parse_question(chat(question_prompt(row["content"] or row["gold"]),
                                       max_tokens=300), row["content"])
        recon = chat(recon_prompt(question), max_tokens=400)
        rec = {**base, "question": question, "recon": recon}
        if is_noanswer(recon):
            return {**rec, "verdict": None, "reason": "noanswer", "keep": True}
        judged = chat(judge_prompt(question, row["gold"], recon), max_tokens=300)
        verdict = parse_judge(judged)
        keep, reason = decide(recon, verdict, None)
        return {**rec, "verdict": verdict, "reason": reason, "keep": keep}
    except Exception as e:  # noqa: BLE001 — telemetry never eats the row
        return {**base, "error": str(e)[:300]}


def recovery_legs(rows: list[dict], top_k: int, args) -> None:
    """Ask OUR engine for each generated question; rank = own engram position."""
    from .search.enhanced_hybrid_search import EnhancedHybridSearchEngine, SearchConfig
    todo = [r for r in rows if r.get("question") and not r.get("error")]
    if not todo:
        return
    engine = EnhancedHybridSearchEngine(
        embeddings_url=args.embeddings_url or os.getenv("EMBEDDINGS_URL",
                                                        "http://localhost:8082"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "qwen3-embedding"),
        config=SearchConfig(),
    )
    try:
        for r in todo:
            try:
                hits = engine.search(r["question"], domain="memory",
                                     top_k=max(top_k, 20))
                ids = [h.document_id for h in hits]
                r["recovery_rank"] = (ids.index(r["memory_id"]) + 1) \
                    if r["memory_id"] in ids else None
            except Exception as e:  # noqa: BLE001 — recovery degrades to None
                print(f"  recovery leg error for {r['memory_id']}: {e}", file=sys.stderr)
    finally:
        engine.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--drain", action="store_true", help="consume the create_memory queue")
    ap.add_argument("--ids", default=None, help="comma-separated memory ids")
    ap.add_argument("--since-days", type=int, default=None,
                    help="sweep: all memories created in the last N days")
    ap.add_argument("--enqueue", action="store_true",
                    help="queue the ids instead of probing (smoke test of the write path)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--uri", default=None, help="Memgraph bolt URI (default: MEMGRAPH_URI)")
    ap.add_argument("--embeddings-url", default=None)
    ap.add_argument("--association", action="store_true",
                    help="enable the cortex preset (ENGRAM_CORTEX_PRESET) for the "
                         "recovery leg — use it if your server runs with the preset")
    ap.add_argument("--plasticity", action="store_true",
                    help="read edge plastic_weight in association scoring "
                         "(ENGRAM_EDGE_PLASTICITY), matching engram-query")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reprobe", action="store_true")
    args = ap.parse_args(argv)

    if args.enqueue:
        ids = [i.strip() for i in (args.ids or "").split(",") if i.strip()]
        ok = sum(1 for i in ids if enqueue(i, source="cli"))
        print(f"enqueued {ok}/{len(ids)} -> {queue_path()}")
        return 0

    ids: list[str] = []
    if args.drain:
        ids += read_queue()
    if args.ids:
        ids += [i.strip() for i in args.ids.split(",") if i.strip()]
    try:
        if args.since_days:
            ids += recent_ids(args.since_days, args.uri)
    except Exception as e:  # noqa: BLE001 — one clear line, not a traceback
        print(f"cannot reach Memgraph for sweep (MEMGRAPH_URI / --uri): {e}",
              file=sys.stderr)
        return 2
    seen, uniq = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            uniq.append(i)
    if not args.reprobe:
        done = read_cache_ids()
        uniq = [i for i in uniq if i not in done]
    if args.limit:
        uniq = uniq[:args.limit]
    if not uniq:
        print("nothing to probe")
        return 0

    if args.association:
        os.environ["ENGRAM_CORTEX_PRESET"] = "1"
    if args.plasticity:
        os.environ["ENGRAM_EDGE_PLASTICITY"] = "1"
    try:
        rows = fetch_rows(uniq, args.uri) if uniq else {}
    except Exception as e:  # noqa: BLE001 — one clear line, not a traceback
        print(f"cannot reach Memgraph (MEMGRAPH_URI / --uri): {e}", file=sys.stderr)
        return 2
    if uniq and not rows and not args.since_days:
        print("no :Memory rows found — is Memgraph reachable? "
              "(MEMGRAPH_URI / --uri)", file=sys.stderr)
    missing = len(uniq) - len(rows)
    if missing:
        print(f"skipped (no :Memory row): {missing}", file=sys.stderr)
    todo = [i for i in uniq if i in rows and rows[i]["status"] != "archived"
            and rows[i]["content"]]
    print(f"to probe: {len(todo)} (top_k={args.top_k})", file=sys.stderr)

    probed = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(probe_legs, mid, rows[mid]) for mid in todo]
        for n, fut in enumerate(futs, 1):
            probed.append(fut.result())
            if n % 10 == 0 or n == len(todo):
                print(f"  probed {n}/{len(todo)}", file=sys.stderr)

    recovery_legs(probed, args.top_k, args)
    for r in probed:
        r["class"] = classify(r, args.top_k)

    cpath = Path(cache_path())
    cpath.parent.mkdir(parents=True, exist_ok=True)
    with cpath.open("a") as fh:
        for r in probed:
            fh.write(json.dumps(r) + "\n")

    summary = summarize(probed, args.top_k)
    summary["cache"] = str(cpath)
    print(json.dumps(summary, indent=1))
    errs = sum(1 for r in probed if r.get("error"))
    return 3 if probed and errs > len(probed) * 0.5 else 0


if __name__ == "__main__":
    sys.exit(main())
