"""Causal mining: execution/session traces -> typed synapses.

Edge vocabulary: CAUSED_BY (outcome<-root cause), RESOLVED_BY (failure->fix),
SUPERSEDES (new->old). Every applied edge carries edu_phase=2,
edu_job='mine_causal', evidence, confidence.

Stages (each separately runnable; only `extract` needs a chat model):
    scan    deterministic harvest of candidate episodes + failure/fix windows
    extract LLM relation proposals (JSONL in/out), endpoint via env:
            LLM_URL (default http://localhost:8080/v1), ENGRAM_LLM_MODEL
    apply   write approved candidates as marker-tagged edges (dry unless
            --apply given). Review the JSONL proposals before applying.

Usage:
    python -m engram_cortex.eval.mine_causal --scan --out causal_scan.jsonl
    python -m engram_cortex.eval.mine_causal --extract --input causal_scan.jsonl \
        --out causal_proposals.jsonl --limit 500
    python -m engram_cortex.eval.mine_causal --apply --input causal_proposals.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from .common import connect, run_ro

VALID_RELS = {"CAUSED_BY", "RESOLVED_BY", "SUPERSEDES"}
CONF_FLOOR = 0.6

FAILURE_RE = re.compile(
    r"\b(error|failed|failure|exception|traceback|crash|bug|broken|timeout|"
    r"refus\w*|denied|OOM|out of memory|corrupt\w*)\b", re.I)
FIX_RE = re.compile(
    r"\b(fix\w*|resolve[ds]?|root cause|repair\w*|patch\w*|workaround\w*|"
    r"solve[ds]?|corrected|restored|replaced|migrat\w+ed|supersede\w*)\b", re.I)

PROMPT_TMPL = """You are a memory-graph annotator for an agent Memory Domain.
From the episode below, extract ONLY relations you can ground in explicit text.
Return strict JSON: {"edges":[{"src":"<id>","dst":"<id>","rel":"CAUSED_BY|RESOLVED_BY|SUPERSEDES","evidence":"<short quote>","confidence":0.0-1.0}]}
Semantics (read edges as passive English): (outcome) CAUSED_BY (root cause); (failure) RESOLVED_BY (fix record); (newer) SUPERSEDES (older).
Only use the ids given. No edge is a valid answer if the text does not support it.
Think briefly (no long deliberation), then output ONLY the JSON object.

EPISODE IDS AND TEXT:
{blocks}

JSON only:"""


# ---------------------------------------------------------------------------
# deterministic scan
# ---------------------------------------------------------------------------

def harvest_windows(text: str, window: int = 700, max_windows: int = 3) -> list[dict]:
    """Paragraph-ish windows containing failure vocabulary AND (ideally) fix vocabulary."""
    out = []
    step = max(window // 2, 1)
    for start in range(0, max(len(text) - window, 1), step):
        w = text[start:start + window]
        f, x = FAILURE_RE.findall(w), FIX_RE.findall(w)
        if f and x:
            out.append({"window": w, "failure_hits": len(f), "fix_hits": len(x)})
            if len(out) >= max_windows:
                break
    return out


TURN_RE = re.compile(r"^\s*(user\]|assistant\]|system:)")


def is_turn_fragment(ep: dict) -> bool:
    """Per-turn conversation fragments: already NEXT-linked, low graph value."""
    return bool(TURN_RE.match(ep.get("text", "")))


def scan_episodes(drv, limit: int | None = None, wide: bool = False) -> list[dict]:
    where = "n.memory_type IN ['execution','session'] AND n.content IS NOT NULL " \
            "AND size(n.content) > 400 AND n.memory_id IS NOT NULL"
    lim = f"LIMIT {int(limit)}" if limit else ""
    rows = run_ro(drv, f"""
MATCH (n:Memory) WHERE {where}
RETURN n.memory_id AS id, n.memory_type AS mt,
       substring(n.content, 1, 6000) AS text, toString(n.timestamp) AS ts
ORDER BY ts {lim}
""")
    episodes = []
    for r in rows:
        if is_turn_fragment(r):
            continue
        wins = harvest_windows(r["text"] or "")
        if not wins and wide:
            t = r["text"] or ""
            if FAILURE_RE.search(t) or FIX_RE.search(t):
                wins = [{"window": t[:700], "failure_hits": 0, "fix_hits": 0}]
        if wins:
            episodes.append({"id": r["id"], "type": r["mt"], "ts": r["ts"],
                             "text": (r["text"] or "")[:6000],
                             "windows": len(wins)})
    return episodes


def scan_pairs(drv, max_pairs: int = 500) -> list[dict]:
    """Time-adjacent session-level episodes where the earlier contains
    failure vocabulary and the later contains fix vocabulary. NEXT edges are
    deliberately NOT used: they typically link conversation turn-fragments
    to each other, not episodes to episodes."""
    rows = run_ro(drv, """
MATCH (n:Memory)
WHERE n.memory_type IN ['execution','session'] AND n.content IS NOT NULL
  AND n.memory_id IS NOT NULL AND n.timestamp IS NOT NULL
RETURN n.memory_id AS id, toString(n.timestamp) AS ts,
       substring(n.content, 1, 6000) AS t
ORDER BY ts
""")
    eps = [r for r in rows if not is_turn_fragment(r)]
    fails = [i for i, r in enumerate(eps) if FAILURE_RE.search(r["t"] or "")]
    pairs = []
    for i in fails:
        # look ahead up to 3 later episodes for a fix
        for j in range(i + 1, min(i + 4, len(eps))):
            if FIX_RE.search(eps[j]["t"] or ""):
                a, b = eps[i], eps[j]
                pairs.append({"id": f"{a['id']}|{b['id']}", "pair": [a["id"], b["id"]],
                              "type": "pair", "ts": a["ts"],
                              "text": (f"EPISODE A, id={a['id']} (earlier; contains the failure):\n"
                                       f"{(a['t'] or '')[:2500]}\n\n"
                                       f"EPISODE B, id={b['id']} (later session; contains the fix):\n"
                                       f"{(b['t'] or '')[:2500]}\n\n"
                                       f"For this pair the valid edge is A RESOLVED_BY B "
                                       f"(src=A the failure, dst=B the fix; read it as 'A was "
                                       f"resolved by B'); never the reverse, and CAUSED_BY from B's "
                                       f"stated root cause to A only if text supports it."),
                              "windows": 1})
                break
            if len(pairs) >= max_pairs:
                break
        if len(pairs) >= max_pairs:
            break
    return pairs


# ---------------------------------------------------------------------------
# LLM extract (pure parse is unit-tested)
# ---------------------------------------------------------------------------

def build_prompt(episodes: list[dict]) -> str:
    def hdr(e):
        return ("ids=" + ", ".join(e["pair"])) if e.get("pair") else ("id=" + e["id"])
    blocks = "\n\n".join(f"--- {hdr(e)} ---\n{e['text'][:3200]}" for e in episodes)
    # NOTE: replace(), not format(): the template contains literal JSON braces.
    return PROMPT_TMPL.replace("{blocks}", blocks)


def parse_llm_edges(raw: str) -> list[dict]:
    """Strict extraction of {edges:[...]} from a model reply. Malformed -> [].

    Tolerates code fences and prose around a JSON object; NEVER invents edges.
    """
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    edges = obj.get("edges")
    if not isinstance(edges, list):
        return []
    out = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        rel = str(e.get("rel", "")).upper()
        src, dst = str(e.get("src", "")), str(e.get("dst", ""))
        conf = e.get("confidence")
        if rel not in VALID_RELS or not src or not dst or src == dst:
            continue
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            continue
        if not (CONF_FLOOR <= conf <= 1.0):
            continue
        out.append({"src": src, "dst": dst, "rel": rel,
                    "evidence": str(e.get("evidence", ""))[:300],
                    "confidence": round(conf, 3)})
    return out


def call_local_model(prompt: str, base: str, model: str, api_key: str) -> str:
    import requests
    r = requests.post(f"{base}/chat/completions",
                      headers={"Authorization": f"Bearer {api_key}"},
                      json={"model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.2, "max_tokens": 4000,
                            "chat_template_kwargs": {"thinking_budget": 1500}},
                      timeout=600)
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    # Thinking-style servers may leave content empty until reasoning ends:
    # the JSON answer can land in either field — parse the union.
    return (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")


# ---------------------------------------------------------------------------
# apply (graph writes; marker-tagged)
# ---------------------------------------------------------------------------

def apply_edges(drv, cands: list[dict], dry: bool = True) -> dict:
    """Create edges between existing Memory nodes. Dry by default."""
    created = skipped = 0
    reasons: dict[str, int] = {}
    for c in cands:
        exists = run_ro(drv, """
MATCH (a:Memory {memory_id: $s}), (b:Memory {memory_id: $d})
RETURN count(*) AS n""", s=c["src"], d=c["dst"])
        if not exists[0]["n"]:
            skipped += 1
            reasons["endpoints-missing"] = reasons.get("endpoints-missing", 0) + 1
            continue
        dup = run_ro(drv, """
MATCH (a:Memory {memory_id: $s})-[e]->(b:Memory {memory_id: $d})
WHERE type(e) = $rel RETURN count(e) AS n""", s=c["src"], d=c["dst"], rel=c["rel"])
        if dup[0]["n"]:
            skipped += 1
            reasons["already-present"] = reasons.get("already-present", 0) + 1
            continue
        if dry:
            created += 1  # would-create tally
            continue
        with drv.session() as s:
            s.run(f"""
MATCH (a:Memory {{memory_id: $s}}), (b:Memory {{memory_id: $d}})
CREATE (a)-[e:{c["rel"]} {{edu_phase: 2, edu_job: 'mine_causal',
    evidence: $ev, confidence: $cf, created_at: $now}}]->(b)""",
                  s=c["src"], d=c["dst"], ev=c["evidence"], cf=c["confidence"],
                  now=datetime.now(timezone.utc).isoformat())
        created += 1
    return {"would_create" if dry else "created": created,
            "skipped": skipped, "skip_reasons": reasons}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--scan", action="store_true")
    g.add_argument("--extract", action="store_true")
    g.add_argument("--apply", action="store_true")
    ap.add_argument("--input")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted --extract run (append + progress sidecar)")
    ap.add_argument("--uri", default=None)
    ap.add_argument("--force", action="store_true",
                    help="override the ENGRAM_PROTECTED_URI apply guard")
    ap.add_argument("--wide", action="store_true",
                    help="scan: also include single-vocabulary episodes for the LLM to judge")
    ap.add_argument("--batch", type=int, default=4, help="episodes per LLM call")
    args = ap.parse_args(argv)

    effective_uri = args.uri or os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687")
    protected = os.environ.get("ENGRAM_PROTECTED_URI", "")
    if args.apply and protected and protected in effective_uri and not args.force:
        print("REFUSED: apply against ENGRAM_PROTECTED_URI requires --force", file=sys.stderr)
        return 3

    def write(rec: dict, fh) -> None:
        fh.write(json.dumps(rec, default=str) + "\n")

    if args.scan:
        drv = connect(args.uri)
        try:
            eps = scan_episodes(drv, args.limit * 4 or None, wide=args.wide)
            pairs = scan_pairs(drv)
        finally:
            drv.close()
        out = Path(args.out or "causal_scan.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as fh:
            for e in eps + pairs:
                write(e, fh)
        print(f"episodes: {len(eps)} | failure->fix pairs: {len(pairs)} -> {out}")
        return 0

    if args.extract:
        base = os.environ.get("LLM_URL", "http://localhost:8080/v1")
        model = os.environ.get("ENGRAM_LLM_MODEL", "local-model")
        key = os.environ.get("LLM_API_KEY", "")
        src = Path(args.input or "causal_scan.jsonl")
        if not src.exists():
            print(f"missing scan file {src}", file=sys.stderr)
            return 1
        eps = [json.loads(ln) for ln in src.read_text().splitlines() if ln.strip()][:args.limit]
        out = Path(args.out or "causal_pilot.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        n_ep = n_edge = n_err = 0
        # --resume: continue an interrupted run. Output is appended and each
        # batch is flushed; a sidecar progress file records the episode cursor
        # so a hard kill loses at most the batch in flight.
        prog = out.with_suffix(out.suffix + ".progress")
        start = 0
        mode = "w"
        if args.resume and out.exists() and prog.exists():
            try:
                start = int(prog.read_text().strip())
            except ValueError:
                start = 0
            mode = "a"
            n_ep = start
            print(f"resuming at episode {start} ({out})", file=sys.stderr)
        with out.open(mode) as fh:
            for b0 in range(start, len(eps), args.batch):
                batch = eps[b0:b0 + args.batch]
                ids = set()
                for e in batch:
                    ids.add(e["id"])
                    ids.update(e.get("pair", []))
                try:
                    raw = call_local_model(build_prompt(batch), base, model, key)
                    edges = parse_llm_edges(raw)
                except Exception as e:  # noqa: BLE001
                    n_err += 1
                    print(f"  batch {b0} error: {e}", file=sys.stderr)
                    continue
                for c in edges:
                    if c["src"] in ids and c["dst"] in ids:
                        c["source"] = "mine_causal"
                        fh.write(json.dumps(c) + "\n")
                        n_edge += 1
                n_ep += len(batch)
                fh.flush()
                prog.write_text(str(n_ep))
                if n_ep % 100 < args.batch:
                    print(f"  {n_ep}/{len(eps)} episodes, {n_edge} candidate edges",
                          file=sys.stderr)
        print(f"pilot: {n_ep} episodes -> {n_edge} candidate edges "
              f"({n_err} batch errors) -> {out}")
        return 0

    if args.apply:
        cands = [json.loads(ln) for ln in Path(args.input).read_text().splitlines() if ln.strip()]
        drv = connect(args.uri)
        try:
            rep = apply_edges(drv, cands, dry=not args.apply)
        finally:
            drv.close()
        print(json.dumps(rep, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
