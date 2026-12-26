#!/usr/bin/env python3
"""engram-cortex importer (spike 006, v0) — warm-start bridge from files to engrams.

Turns what people ALREADY write — CLAUDE.md / AGENTS.md memory files, Obsidian-style
markdown vaults, journal exports — into engrams, instead of making adopters start from
an empty graph. Design rules (learned the hard way by this project's predecessor, the
14k-chunk Knowledge Domain):

  * chunks are SUBSTRATE, not citizens: imported text lands as memory_type='reference'
    with needs_triage=true — searchable by BM25/embedding, but promotion to first-class
    memory happens only by distillation (--distill, v1) or use. No bulk-ingestion prestige.
  * the file's OWN mtime becomes the engram timestamp, so temporal recall
    ("what changed before May") works over imported history, not just import date.
  * idempotent: content hash per chunk; re-imports skip unchanged text.
  * provenance: source_path + import_batch recorded; CREATED_BY agent node mirrors
    the write path.

Usage:
  python -m engram_cortex.importer <path> [--uri bolt://localhost:7687] [--glob '*.md']
      [--include-txt] [--limit N] [--dry-run] [--embed/--no-embed] [--batch NAME]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

MAX_FILE_BYTES = 200_000
CHUNK_MIN, CHUNK_TARGET, CHUNK_MAX = 200, 900, 1400
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
FRONT_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    meta: dict[str, str] = {}
    m = FRONT_RE.match(text)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, _, v = line.partition(":")
                meta[k.strip()] = v.strip().strip("\"'")
        return meta, text[m.end():]
    return meta, text


def chunk_markdown(text: str) -> list[tuple[str, str]]:
    """Heading-aware chunks: [(heading_path, body)]. Small files collapse into one
    file-level chunk (short decision-memos are the point, not noise to drop);
    oversize paragraphs split at blank lines."""
    sections: list[tuple[list[str], list[str]]] = []
    stack: list[str] = []
    body: list[str] = []
    for line in text.splitlines():
        hm = HEADING_RE.match(line)
        if hm:
            if body or not sections:
                sections.append((list(stack), body))
                body = []
            level = len(hm.group(1))
            stack = stack[: level - 1] + [hm.group(2).strip()]
        else:
            body.append(line)
    sections.append((stack, body))

    chunks: list[tuple[str, str]] = []
    for headings, lines in sections:
        raw = "\n".join(lines).strip()
        path = " > ".join(h for h in headings if h)
        if not raw:
            continue
        para, paras = [], []
        for ln in raw.split("\n"):
            if ln.strip() == "":
                if para:
                    paras.append("\n".join(para))
                    para = []
            else:
                para.append(ln)
        if para:
            paras.append("\n".join(para))
        buf = ""
        for p in paras:
            if len(buf) + len(p) + 2 <= CHUNK_TARGET and len(buf) <= CHUNK_MAX:
                buf = (buf + "\n\n" + p).strip()
            else:
                if buf:
                    chunks.append((path, buf))
                while len(p) > CHUNK_MAX:  # pathological single paragraph
                    cut = p.rfind(" ", 0, CHUNK_MAX)
                    cut = cut if cut > CHUNK_MIN else CHUNK_MAX
                    chunks.append((path, p[:cut].strip()))
                    p = p[cut:].strip()
                buf = p
        if buf.strip():
            chunks.append((path, buf.strip()))
    return chunks


def engram_text(path_title: str, heading: str, body: str) -> str:
    prefix = " | ".join(x for x in (path_title, heading) if x)
    return f"{prefix}\n{body}" if prefix else body


def iter_files(root: Path, patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    if root.is_file():
        return [root]
    for pat in patterns:
        out.extend(p for p in root.rglob(pat)
                   if p.is_file() and not any(
                       part.startswith(".") for part in p.relative_to(root).parts)
                   and p.stat().st_size <= MAX_FILE_BYTES)
    return sorted(set(out))


def get_db(uri: str):
    from neo4j import GraphDatabase
    user = os.getenv("MEMGRAPH_USER", "memgraph")
    pw = os.getenv("MEMGRAPH_PASSWORD", "memgraph")
    return GraphDatabase.driver(uri, auth=(user, pw))


def embed(text: str) -> list[float] | None:
    url = os.getenv("LLAMA_EMBEDDINGS_URL") or os.getenv("LLM_URL", "").rsplit("/v1", 1)[0]
    if not url:
        return None
    try:
        import requests
        r = requests.post(f"{url.rstrip('/')}/v1/embeddings",
                          json={"input": text[:4000], "model": "qwen3-embedding"},
                          timeout=60)
        r.raise_for_status()
        return r.json()["data"][0]["embedding"]
    except Exception:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="engram-cortex-import")
    ap.add_argument("root", help="file or directory to import")
    ap.add_argument("--uri", default=os.getenv("MEMORY_URI", "bolt://localhost:7687"))
    ap.add_argument("--glob", action="append", default=None,
                    help="patterns (default: *.md, optionally *.txt)")
    ap.add_argument("--include-txt", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="max chunks (0 = all)")
    ap.add_argument("--batch", default="", help="import batch label (default: timestamped)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.root).expanduser().resolve()
    files = iter_files(root, args.glob or (["*.md", "*.txt"] if args.include_txt else ["*.md"]))
    if not files:
        print(f"no importable files under {root}", file=sys.stderr)
        return 2
    batch = args.batch or f"import-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    print(f"{len(files)} files, batch {batch}, uri {args.uri}", flush=True)

    drv = None if args.dry_run else get_db(args.uri)
    sess = drv.session() if drv else None
    n_written = n_skipped = n_embedded = 0
    try:
        for f in files:
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except Exception as e:  # noqa: BLE001
                print(f"skip {f}: {e}", file=sys.stderr)
                continue
            meta, body = parse_frontmatter(text)
            title = meta.get("title") or (f.stem if f.stem not in
                                          ("CLAUDE", "AGENTS") else f"{root.name}: {f.stem}")
            mtime = datetime.fromtimestamp(f.stat().st_mtime, tz=timezone.utc)
            for heading, chunk in chunk_markdown(body):
                if args.limit and n_written + n_skipped >= args.limit:
                    break
                content = engram_text(title, heading, chunk)
                if len(content.strip()) < 60:  # truly empty/junk fragments only
                    continue
                src_hash = hashlib.sha256(
                    (str(f) + "\0" + content).encode()).hexdigest()[:32]
                if args.dry_run:
                    print(f"[dry] {f.name} :: {content[:70]!r}")
                    continue
                exists = sess.run(
                    "MATCH (m:Memory {src_hash: $h}) RETURN count(m) AS c", h=src_hash).single()
                if exists and exists["c"]:
                    n_skipped += 1
                    continue
                emb = None if args.no_embed else embed(content)
                if emb:
                    n_embedded += 1
                mid = f"imp_{src_hash}"
                emb_props = (
                    "embedding: $emb, neural_embedding: $emb,\n"
                    "                        neural_embedding_model: 'qwen3-embedding',\n"
                    "                        neural_embedding_dimensions: size($emb),"
                    if emb else "")
                sess.run(
                    f"""
                    CREATE (m:Memory:Engram {{
                        memory_id: $mid, content: $content,
                        memory_type: 'reference', title: $title,
                        importance: 0.5, q_value: 0.5,
                        epistemic_tier: 'T2', needs_triage: true,
                        source: 'importer', source_path: $path,
                        source_mtime: $mtime, src_hash: $h, import_batch: $batch,
                        created_at: $now, timestamp: $mtime,
                        content_preview: $preview, access_count: 0,
                        {emb_props}
                        token_cost: $token_cost
                    }})
                    MERGE (a:Agent {{name: 'importer'}})
                    MERGE (m)-[:CREATED_BY]->(a)
                    """,
                    mid=mid, content=content, title=title, path=str(f),
                    mtime=mtime.isoformat(), h=src_hash, batch=batch,
                    now=datetime.now(timezone.utc).isoformat(),
                    preview=content[:100], emb=emb,
                    token_cost=int(len(content) * 1.3))
                n_written += 1
                if n_written % 50 == 0:
                    print(f"written {n_written} (embedded {n_embedded}, skipped {n_skipped})",
                          flush=True)
            if args.limit and n_written + n_skipped >= args.limit:
                break
    finally:
        if sess:
            sess.close()
        if drv:
            drv.close()
    print(f"DONE batch={batch} written={n_written} embedded={n_embedded} skipped={n_skipped}")
    print("next: run the answerability triage pass over needs_triage=true (v1); "
          "chunks stay substrate until they earn promotion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
