"""Consolidation: community -> distilled Wisdom records + spine edges + vault notes.

Pipeline:
  python -m engram_cortex.eval.consolidate --list-communities --top 60 --out curriculum.json
  python -m engram_cortex.eval.consolidate --run --curriculum curriculum.json [--apply]

Design:
- Salience = importance (run eval/plasticity.py first to make it
  outcome-validated — consolidation then ranks by evidence, not
  self-reported importance).
- Very large communities are EXCLUDED (too coarse for 1-3 distillates);
  the size band is configurable via ENGRAM_MIN_COMM / ENGRAM_MAX_COMM.
- Community -1 (the unassigned bucket) is excluded.
- Everything tagged edu_phase=3 / edu_job='consolidate'; nodes carry BOTH
  embedding and neural_embedding (vector-index visibility rule).
- Requires an OpenAI-compatible chat endpoint (LLM_URL) for distillation.
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

VAULT = Path(os.environ.get("ENGRAM_VAULT_DIR", "vault/insights"))

EXPERIENCE_TYPES = {
    "milestone", "insight", "solution", "breakthrough", "technical",
    "session", "execution", "observation", "operational_lesson", "general",
    "decision", "operational", "technical_insight",
}
MAX_COMM = int(os.environ.get("ENGRAM_MAX_COMM", "2000"))
MIN_COMM = int(os.environ.get("ENGRAM_MIN_COMM", "30"))

PROMPT_TMPL = """You are consolidating a community of related memories from an \
AI agent's experience graph into durable insights.

Community theme members (id | type | head):
{blocks}

Write 1-3 INSIGHTS that a future recall needs: each must synthesize across \
AT LEAST 3 listed members (state what they collectively establish — a pattern, \
a resolved failure mode, a decision with its outcome chain). Not summaries of \
one record. Prefer insights about what is TRUE NOW and WHAT WORKED.

Respond with JSON only:
{{"insights": [{{"title": "...", "statement": "2-4 sentences",
  "evidence": ["id1", "id2", "id3", ...]}}]}}"""


# ------------------------------------------------------------------ pure fns

def build_prompt(members: list[dict]) -> str:
    blocks = "\n".join(
        f"{m['id']} | {m['mt']} | {(m['head'] or '')[:160]}" for m in members)
    return PROMPT_TMPL.replace("{blocks}", blocks)


def parse_insights(raw: str, valid_ids: set[str]) -> list[dict]:
    """Hallucination firewall: JSON-only, evidence ids must be community members."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    seen_titles: set[str] = set()
    for it in data.get("insights", []) if isinstance(data, dict) else []:
        if not isinstance(it, dict):
            continue
        title = str(it.get("title", "")).strip()
        stmt = str(it.get("statement", "")).strip()
        ev = [e for e in (it.get("evidence") or []) if e in valid_ids]
        ev = list(dict.fromkeys(ev))
        if not title or len(stmt) < 40 or len(ev) < 3:
            continue
        key = title.lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)
        out.append({"title": title[:200], "statement": stmt, "evidence": ev})
    return out[:3]


def slugify(title: str) -> str:
    s = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:60] or "insight"


def vault_note(ins: dict, cid: int, ts: str) -> str:
    ev = "\n".join(f"  - {e}" for e in ins["evidence"])
    return (f"---\n"
            f"type: wisdom\n"
            f"title: {json.dumps(ins['title'])}\n"
            f"importance: 0.85\n"
            f"created: {ts}\n"
            f"valid_from: {ts}\n"
            f"community: {cid}\n"
            f"source_episodes:\n{ev}\n"
            f"---\n\n"
            f"# {ins['title']}\n\n{ins['statement']}\n")


# ---------------------------------------------------------------------- graph

def list_communities(drv, top: int, out_path: Path) -> dict:
    rows = _communities(drv, top)
    header = {"generated_note": "communities >=2000 excluded (sub-clustering = "
                                "follow-up), -1 unassigned excluded; salience = "
                                "post-recalibration importance",
              "communities": rows}
    out_path.write_text(json.dumps(header, indent=2, default=str))
    return header


def _communities(drv, top: int) -> list[dict]:
    from collections import defaultdict
    per: dict[int, list] = defaultdict(list)
    total: dict[int, int] = {}
    with drv.session() as s:
        sizes = list(s.run(
            """MATCH (m:Memory) WHERE m.community_id >= 0
            AND coalesce(m.quarantined,false) = false
            WITH m.community_id AS cid, count(*) AS n
            WHERE n >= $mn AND n <= $mx RETURN cid, n""",
            mn=MIN_COMM, mx=MAX_COMM))
        for x in sizes:
            total[x["cid"]] = x["n"]
        rows = s.run(
            """MATCH (m:Memory) WHERE m.community_id >= 0
            AND coalesce(m.quarantined,false) = false
            RETURN m.community_id AS cid, m.memory_id AS id,
                   m.memory_type AS mt, coalesce(m.importance, 0.5) AS imp,
                   left(coalesce(m.content, ''), 300) AS head""")
        for r in rows:
            if (r["mt"] or "") in EXPERIENCE_TYPES:
                per[r["cid"]].append(dict(r))
    comms = []
    for cid, members in per.items():
        if cid not in total:      # outside the 30..2000 size band
            continue
        members.sort(key=lambda m: -float(m["imp"]))
        score = sum(float(m["imp"]) for m in members[:60])
        comms.append({"cid": cid, "size": total[cid], "score": round(score, 2),
                      "members": members[:60]})
    comms.sort(key=lambda c: -c["score"])
    return comms[:top]


def drv_query(drv, q, **p):
    with drv.session() as s:
        return list(s.run(q, **p))


def apply_insight(drv, ins: dict, cid: int, dry: bool, ts: str) -> dict:
    """Write one distilled node + spine edges + vault note. Returns report."""
    slug = slugify(ins["title"])
    if dry:
        return {"cid": cid, "title": ins["title"], "edges": len(ins["evidence"]),
                "dry": True, "vault": f"{slug}.md"}
    vec = request_embedding(ins["statement"])
    content = f"{ins['title']}. {ins['statement']}"
    from neo4j import GraphDatabase  # noqa: F401  (type check comfort)
    with drv.session() as s:
        rec = s.run("""
CREATE (w:Memory:Insight:Wisdom:Engram)
SET w.memory_id = $mid, w.content = $content, w.memory_type = 'wisdom',
    w.title = $title, w.importance = 0.85, w.q_value = 0.85,
    w.timestamp = $ts, w.created_at = $ts, w.source = 'engram-consolidation',
    w.edu_phase = 3, w.edu_job = 'consolidate', w.community_id = $cid,
    w.context_tags = $tags, w.content_preview = left($content, 100),
    w.token_cost = toInteger($len * 1.3), w.access_count = 0,
    w.embedding = $vec, w.neural_embedding = $vec,
    w.neural_embedding_dimensions = $dim,
    w.neural_embedding_generated = $ts,
    w.neural_embedding_model = $model
RETURN w.memory_id AS id""",
            mid=f"wisdom_{cid}_{slug[:24]}_{ts[11:19].replace(':', '')}",
            content=content, title=ins["title"], ts=ts, cid=cid,
            tags=["consolidated", "edu_phase_3", f"community_{cid}"],
            len=len(content), vec=vec, dim=len(vec) if vec else 0,
            model=os.environ.get("EMBEDDING_MODEL", "qwen3-embedding")).single()
        n_edges = 0
        for ev in ins["evidence"]:
            r = s.run("""MATCH (a:Memory {memory_id: $ev})
            WHERE NOT a:Wisdom
            MATCH (w:Memory {memory_id: $wid})
            MERGE (a)-[e:CONSOLIDATED_INTO]->(w)
            SET e.method = 'edu_consolidate', e.edu_phase = 3,
                e.edu_job = 'consolidate', e.created_at = $ts
            RETURN count(e) AS n""", ev=ev, wid=rec["id"], ts=ts).single()
            n_edges += int(r["n"] or 0)
    VAULT.mkdir(parents=True, exist_ok=True)
    note = vault_note(ins, cid, ts)
    (VAULT / f"{slug}.md").write_text(note)
    return {"cid": cid, "id": rec["id"], "edges": n_edges, "vault": f"{slug}.md"}


def request_embedding(text: str) -> list[float] | None:
    import urllib.request
    url = os.environ.get("EMBEDDINGS_URL", "http://localhost:8082")
    key = os.environ.get("EMBEDDINGS_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        req = urllib.request.Request(
            f"{url}/v1/embeddings",
            data=json.dumps({"model": os.environ.get("EMBEDDING_MODEL", "qwen3-embedding"),
                             "input": text[:4000]}).encode(),
            headers=headers)
        return json.loads(urllib.request.urlopen(req, timeout=90).read()
                          )["data"][0]["embedding"]
    except Exception:
        return None


def call_model(prompt: str) -> str:
    import urllib.request
    base = os.environ.get("LLM_URL", "http://localhost:8080/v1")
    model = os.environ.get("ENGRAM_LLM_MODEL", "local-model")
    key = os.environ.get("LLM_API_KEY", "")
    body = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2, "max_tokens": 4000,
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{base}/chat/completions", data=json.dumps(body).encode(),
        headers=headers)
    data = json.loads(urllib.request.urlopen(req, timeout=600).read())
    ch = data["choices"][0]["message"]
    return (ch.get("content") or "") + "\n" + (ch.get("reasoning_content") or "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-communities", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--out", default="curriculum.json")
    ap.add_argument("--curriculum", default="curriculum.json")
    ap.add_argument("--uri", default=os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="override the ENGRAM_PROTECTED_URI apply guard")
    a = ap.parse_args(argv)

    from neo4j import GraphDatabase
    protected = os.environ.get("ENGRAM_PROTECTED_URI", "")
    if protected and protected in a.uri and a.apply and not a.force:
        print("REFUSED: apply against ENGRAM_PROTECTED_URI requires --force", file=sys.stderr)
        return 3

    if a.list_communities:
        drv = GraphDatabase.driver(a.uri, auth=(os.environ.get("MEMGRAPH_USER", "memgraph"),
                                              os.environ.get("MEMGRAPH_PASSWORD", "memgraph")))
        try:
            h = list_communities(drv, a.top, Path(a.out))
            sizes = sorted(c["size"] for c in h["communities"])
            p50 = sizes[len(sizes) // 2] if sizes else 0
            print(f"curriculum: {len(h['communities'])} communities, "
                  f"p50 size {p50}, total members "
                  f"{sum(c['size'] for c in h['communities'])} -> {a.out}")
        finally:
            drv.close()
        return 0

    if a.run:
        curriculum = json.load(open(a.curriculum))["communities"]
        if a.limit:
            curriculum = curriculum[:a.limit]
        drv = GraphDatabase.driver(a.uri, auth=(os.environ.get("MEMGRAPH_USER", "memgraph"),
                                              os.environ.get("MEMGRAPH_PASSWORD", "memgraph")))
        report = []
        try:
            for c in curriculum:
                members = c["members"]
                valid = {m["id"] for m in members}
                prompt = build_prompt(members[:40])
                try:
                    raw = call_model(prompt)
                except Exception as e:  # noqa: BLE001
                    print(f"  comm {c['cid']}: model error {e}", file=sys.stderr)
                    continue
                insights = parse_insights(raw, valid)
                from datetime import datetime, UTC
                ts = datetime.now(UTC).isoformat()
                for ins in insights:
                    rep = apply_insight(drv, ins, c["cid"],
                                        dry=not a.apply, ts=ts)
                    report.append(rep)
                    print(f"  comm {c['cid']}: {rep.get('id', 'DRY')} "
                          f"edges={rep['edges']}", file=sys.stderr)
                # per-community flush of progress
                Path(str(Path(a.out).parent) + "/consolidate_report.jsonl"
                     ).write_text("\n".join(json.dumps(r) for r in report) + "\n")
        finally:
            drv.close()
        n = len(report)
        weak = [r for r in report if not r.get("dry") and r["edges"] < 3]
        print(f"consolidated: {n} insights written "
              f"({'dry-run' if not a.apply else 'applied'}); "
              f"{len(weak)} under 3 provenance edges")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
