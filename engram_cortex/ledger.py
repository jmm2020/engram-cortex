#!/usr/bin/env python3
"""Graph-native to-do ledger. The memory graph is the system of record — no files.

action_item engrams carry status (open|done|dropped|superseded), priority
(now|next|later), source, created_at, closed_at, superseded_by. `add` uses
create_memory over MCP (embedding pipeline so MAGMA surfaces items
just-in-time via foresight) then sets ledger properties; `list` and `close`
use direct Bolt. NEVER delete — closure is a status change (+SUPERSEDES edge).

Run:
  python -m engram_cortex.ledger add --content "..." --priority next --source "..." [--foresight "Relevant when: ..."]
  python -m engram_cortex.ledger list [--status open] [--priority now]
  python -m engram_cortex.ledger close --id <memory_id> --status done [--superseded-by <id>]
  python -m engram_cortex.ledger seed
"""
import argparse
import asyncio
import datetime
import json
import os
import sys
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[1]
URI = os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687")
AUTH = (os.environ.get("MEMGRAPH_USER", "memgraph"),
        os.environ.get("MEMGRAPH_PASSWORD", "memgraph"))
SERVER_MODULE = "engram_cortex.server"
PY = os.environ.get("ENGRAM_SERVER_PYTHON", sys.executable)
PRIO_ORDER = {"now": 0, "next": 1, "later": 2}


def _env():
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
    env["MEMGRAPH_URI"] = URI
    return env


async def _create_batch(items):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=PY, args=["-m", SERVER_MODULE], env=_env())
    out = []
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            for it in items:
                res = await s.call_tool("create_memory", {
                    "content": it["content"], "memory_type": "action_item",
                    "importance": it.get("importance", 0.6),
                    "foresight": it.get("foresight", ""), "context_tags": it.get("tags", [])})
                txt = res.content[0].text if res.content else "{}"
                try:
                    p = json.loads(txt)
                    mid = p.get("memory_id") or p.get("results", {}).get("m", {}).get("memory_id")
                except Exception:
                    mid = None
                out.append(mid)
    return out


def _set_props(ids_meta):
    d = GraphDatabase.driver(URI, auth=AUTH)
    now = datetime.datetime.now().isoformat(timespec="seconds")
    with d.session() as s:
        for mid, meta in ids_meta:
            if not mid:
                continue
            s.run("MATCH (m:Memory {memory_id:$id}) SET m.status='open', m.priority=$p, "
                  "m.source=$src, m.created_at=$now, m.closed_at=null, m.superseded_by=null",
                  id=mid, p=meta["priority"], src=meta.get("source", ""), now=now)
    d.close()


def add(args):
    meta = {"priority": args.priority, "source": args.source or ""}
    foresight = args.foresight or f"Relevant when: planning or working on {args.source or 'this task'}, deciding next steps"
    tags = ["action_item", "status:open", f"priority:{args.priority}"]
    if args.source:
        tags.append(f"source:{args.source}")
    ids = asyncio.run(_create_batch([{"content": args.content, "foresight": foresight,
                                      "tags": tags, "importance": args.importance}]))
    _set_props(list(zip(ids, [meta])))
    print(f"added {ids[0]} [{args.priority}] {args.content[:70]}")


def list_items(args):
    d = GraphDatabase.driver(URI, auth=AUTH)
    q = "MATCH (m:Memory) WHERE m.memory_type='action_item'"
    if args.status:
        q += " AND m.status=$status"
    if args.priority:
        q += " AND m.priority=$priority"
    q += (" RETURN m.memory_id AS id, m.status AS status, m.priority AS priority, "
          "m.source AS source, m.created_at AS created_at, m.content AS content")
    with d.session() as s:
        rows = [dict(x) for x in s.run(q, status=args.status, priority=args.priority)]
    d.close()
    rows.sort(key=lambda r: (PRIO_ORDER.get(r["priority"], 3), r["created_at"] or ""))
    now = datetime.datetime.now()
    open_n, oldest = 0, 0
    for r in rows:
        age = ""
        if r["created_at"]:
            try:
                age = f"{(now - datetime.datetime.fromisoformat(r['created_at'])).days}d"
            except Exception:
                pass
        if r["status"] == "open":
            open_n += 1
            try:
                oldest = max(oldest, (now - datetime.datetime.fromisoformat(r["created_at"])).days)
            except Exception:
                pass
        print(f"[{r['priority']:5}/{r['status']:10}] {age:>4} {r['id']} ({r['source']}) {r['content'][:64]}")
    print(f"\n{len(rows)} items | {open_n} open | oldest open {oldest}d")


def close(args):
    now = datetime.datetime.now().isoformat(timespec="seconds")
    d = GraphDatabase.driver(URI, auth=AUTH)
    with d.session() as s:
        s.run("MATCH (m:Memory {memory_id:$id}) SET m.status=$status, m.closed_at=$now",
              id=args.id, status=args.status, now=now)
        if args.superseded_by:
            s.run("MATCH (a:Memory {memory_id:$id}), (b:Memory {memory_id:$by}) "
                  "MERGE (a)-[:SUPERSEDES]->(b) SET a.superseded_by=$by", id=args.id, by=args.superseded_by)
    d.close()
    print(f"closed {args.id} -> {args.status}")


SEEDS = [
    ("Write the quickstart docs for the demo corpus", "next", "demo", "Relevant when: onboarding a new user to engram-cortex"),
    ("Benchmark hybrid recall against BM25-only baseline", "now", "demo", "Relevant when: tuning fusion weights or evaluating retrieval changes"),
    ("Schedule nightly consolidation of the demo communities", "later", "demo", "Relevant when: setting up the offline learning loop"),
    ("Review causal-mining proposals before applying edges", "next", "demo", "Relevant when: running mine_causal --extract output through review"),
]


def seed(args):
    items, metas = [], []
    for content, prio, src, foresight in SEEDS:
        items.append({"content": content, "foresight": foresight,
                      "tags": ["action_item", "status:open", f"priority:{prio}", f"source:{src}"],
                      "importance": 0.6})
        metas.append({"priority": prio, "source": src})
    ids = asyncio.run(_create_batch(items))
    _set_props(list(zip(ids, metas)))
    for mid, (content, prio, _, _) in zip(ids, SEEDS):
        print(f"seeded {mid} [{prio}] {content[:60]}")
    print(f"SEED-DONE {sum(1 for i in ids if i)}/{len(SEEDS)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--content", required=True)
    a.add_argument("--priority", default="next", choices=["now", "next", "later"])
    a.add_argument("--source", default="")
    a.add_argument("--foresight", default="")
    a.add_argument("--importance", type=float, default=0.6)
    lst = sub.add_parser("list")
    lst.add_argument("--status", default=None)
    lst.add_argument("--priority", default=None)
    c = sub.add_parser("close")
    c.add_argument("--id", required=True)
    c.add_argument("--status", default="done", choices=["done", "dropped", "superseded"])
    c.add_argument("--superseded-by", default=None)
    sub.add_parser("seed")
    args = ap.parse_args()
    {"add": add, "list": list_items, "close": close, "seed": seed}[args.cmd](args)


if __name__ == "__main__":
    main()