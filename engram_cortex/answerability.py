"""Answerability flywheel queue — every write enqueues itself for probing.

The write path (tools_write) calls enqueue() right after a memory lands; the
companion drain side is `python -m engram_cortex.answerability_probe`
(CLI: engram-answerability). Each enqueued engram gets three probes —
auto-generated evidence-anchored question, prior-knowledge leak probe,
recovery probe against your own search engine — and a verdict class
(good / generic / unfindable / error).

Stdlib-only and fail-silent BY DESIGN: this is telemetry wrapped around the
write path — a queue hiccup must never break or slow an actual memory
creation. Disable entirely with ENGRAM_ANSWERABILITY=0.

Env:
  ENGRAM_ANSWERABILITY      "0" disables enqueueing (default: enabled)
  ENGRAM_ANSWERABILITY_QUEUE  queue JSONL (default ~/.engram-cortex/answerability_queue.jsonl)
  ENGRAM_ANSWERABILITY_CACHE  verdict cache JSONL (default ~/.engram-cortex/answerability_cache.jsonl)
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

DEFAULT_DIR = os.path.join(os.path.expanduser("~"), ".engram-cortex")


def queue_path() -> str:
    return os.environ.get("ENGRAM_ANSWERABILITY_QUEUE",
                           os.path.join(DEFAULT_DIR, "answerability_queue.jsonl"))


def cache_path() -> str:
    return os.environ.get("ENGRAM_ANSWERABILITY_CACHE",
                           os.path.join(DEFAULT_DIR, "answerability_cache.jsonl"))


def enabled() -> bool:
    return os.environ.get("ENGRAM_ANSWERABILITY", "1") not in ("0", "false", "off")


def enqueue(memory_id: str, **extra) -> bool:
    """Append {memory_id, ts, ...extra}. Returns False instead of raising."""
    if not memory_id or not enabled():
        return False
    try:
        path = queue_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rec = {"memory_id": memory_id,
               "ts": datetime.now(timezone.utc).isoformat()}
        rec.update(extra)
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return True
    except Exception:
        return False


def read_queue(path: str | None = None) -> list[str]:
    """Memory ids in queue order, deduped, malformed lines skipped."""
    p = path or queue_path()
    seen, out = set(), []
    try:
        with open(p) as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    mid = json.loads(line).get("memory_id")
                except json.JSONDecodeError:
                    continue
                if mid and mid not in seen:
                    seen.add(mid)
                    out.append(mid)
    except FileNotFoundError:
        pass
    return out


def read_cache_ids(path: str | None = None) -> set[str]:
    """memory_ids already probed without error (skipped on re-runs)."""
    p = path or cache_path()
    out = set()
    try:
        with open(p) as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("memory_id") and not r.get("error"):
                    out.add(r["memory_id"])
    except FileNotFoundError:
        pass
    return out
