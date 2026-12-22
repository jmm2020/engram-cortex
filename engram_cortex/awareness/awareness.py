#!/usr/bin/env python3
"""Retrieval awareness layer — platform context injection for prompts.

build_context(query) -> system-prompt block = registry digest (what/where/why)
+ lifecycle rules + top-k relevant doc chunks (question-token retrieval).

Retrieval beats baking for platform awareness: instead of fine-tuning facts
into a model (which confabulates and forgets general capability), inject a
small, fresh, query-relevant context block at request time.

Configuration (all optional, env-driven):
  ENGRAM_AWARENESS_REGISTRY  YAML file with an `items` list; each item has
                             id / what / where / why / lifecycle. Only
                             lifecycle: permanent items enter the digest.
  ENGRAM_AWARENESS_DOCS      comma-separated files/globs to index, relative
                             to the repo root (default: README.md,docs/**/*.md)
  ENGRAM_AWARENESS_RULES     text file, one lifecycle rule per line (optional)
  ENGRAM_AWARENESS_PRIMING   optional priming note; appended when < 6h old

CLI:
  python -m engram_cortex.awareness.awareness "where do backups live"
  python -m engram_cortex.awareness.awareness --digest-only
Import:
  from engram_cortex.awareness.awareness import build_context, registry_digest
"""
import argparse
import datetime
import glob
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_STOP = {"the", "a", "an", "is", "are", "was", "were", "what", "where", "why", "when", "how", "does",
         "do", "did", "in", "of", "for", "to", "and", "or", "must", "every", "any", "which", "who",
         "under", "with", "before", "after", "into", "its", "it", "this", "that", "be", "by", "on",
         "as", "at", "from", "have", "has", "will", "would", "should", "can", "could", "about", "all",
         "no", "not", "only", "same", "than", "too", "very", "just", "because", "until", "while",
         "both", "each", "more", "most", "other", "some", "such", "own", "hey",
         "team", "let", "your", "you", "my", "me", "we", "our", "their", "there", "here"}

DEFAULT_RULES = [
    "Lifecycle rules: scratch/<name>/ sandboxes have a TTL; retired items go to archive/<YYYY-MM>/<origin>/;",
    "tests live in tests/; infrastructure in deploy/; load-bearing paths are never moved.",
    "Memories go to the graph via create_memory; files are receipts, not memories.",
    "Test-then-done: run tests, show passing output, fix until pass.",
]

_INDEX = None


def _doc_sources() -> list[str]:
    spec = os.environ.get("ENGRAM_AWARENESS_DOCS", "README.md,docs/**/*.md")
    out: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        matches = sorted(glob.glob(str(ROOT / part), recursive=True))
        out.extend(matches or ([str(ROOT / part)] if (ROOT / part).exists() else []))
    return out


def registry_digest() -> str:
    """4W digest (what/where/why) of the permanent items in the registry YAML."""
    path = os.environ.get("ENGRAM_AWARENESS_REGISTRY", "")
    if not path or not Path(path).exists():
        return ""
    try:
        import yaml
    except ImportError:
        return ""
    reg = yaml.safe_load(Path(path).read_text()) or {}
    lines = ["Canonical structure registry (what/where/why):"]
    for i in reg.get("items", []):
        if i.get("lifecycle") == "permanent":
            lines.append(f"- {i['id']}: {i['what']} | where: {i['where']} | why: {i.get('why', '')}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _rules() -> list[str]:
    path = os.environ.get("ENGRAM_AWARENESS_RULES", "")
    if path and Path(path).exists():
        return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]
    return DEFAULT_RULES


def _doc_index():
    idx = []
    for f in _doc_sources():
        p = Path(f)
        if not p.exists():
            continue
        text = p.read_text(errors="replace")
        parts, cur = [], ""
        for line in text.splitlines():
            if line.startswith("#") and cur:
                parts.append(cur)
                cur = ""
            cur += line + "\n"
            if len(cur) > 1200:
                parts.append(cur)
                cur = ""
        if cur:
            parts.append(cur)
        for c in parts:
            try:
                rel = str(p.relative_to(ROOT))
            except ValueError:
                rel = str(p)
            idx.append((rel, c))
    return idx


def retrieve(query, k=3):
    global _INDEX
    if _INDEX is None:
        _INDEX = _doc_index()
    toks = {t for t in re.split(r"[^a-z0-9_./-]+", query.lower())
            if t and t not in _STOP and len(t) > 2}
    scored = []
    for rel, c in _INDEX:
        cl = c.lower()
        s = sum(1 for t in toks if t in cl)
        if s:
            scored.append((s, rel, c))
    scored.sort(key=lambda x: -x[0])
    return [(rel, c.strip()[:1400]) for _, rel, c in scored[:k]]


def build_context(query, k=3):
    today = datetime.date.today()
    lines = [f"Current date: {today.isoformat()} ({today.strftime('%A')}).", ""]
    digest = registry_digest()
    if digest:
        lines += [digest, ""]
    lines += _rules()
    chunks = retrieve(query, k=k)
    if chunks:
        lines += ["", "Relevant platform source excerpts:"]
        for rel, c in chunks:
            lines.append(f"[{rel}]\n{c}")
    pf = os.environ.get("ENGRAM_AWARENESS_PRIMING", "")
    try:
        p = Path(pf)
        if pf and p.exists() and (datetime.datetime.now().timestamp() - p.stat().st_mtime) < 6 * 3600:
            lines += ["", p.read_text().strip()]
    except OSError:
        pass
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?", default="")
    ap.add_argument("--digest-only", action="store_true")
    ap.add_argument("-k", type=int, default=3)
    args = ap.parse_args()
    if args.digest_only:
        print(registry_digest())
    else:
        print(build_context(args.query or "platform structure", k=args.k))


if __name__ == "__main__":
    main()