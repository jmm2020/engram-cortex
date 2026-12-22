#!/usr/bin/env python3
"""Seed a small SYNTHETIC demo cortex into Memgraph.

Loads ~58 engrams: a fictional open-source project ("Lumen", an agent
observability toolkit) plus a knowledge arc of pre-training techniques adapted
from pretrain-index.org (CC0) that demonstrates epistemic-tier tagging (T1
replicated results, T2 a single A/B, T5 an untested hypothesis). Wires typed
synapses (causal chains, SUPERSEDES, CONSOLIDATED_INTO spine, NEXT session
chains, MENTIONS), embeds every engram via the embeddings server, auto-links
SEMANTIC_SIMILARITY edges, and builds the BM25 index.

Nothing here is real data — it exists so you can exercise hybrid recall,
the association channel, plasticity, and the eval harness end to end.

Usage (from the repo root):
  MEMGRAPH_URI=bolt://localhost:7687 EMBEDDINGS_URL=http://localhost:8082 \
      python3 examples/seed_demo.py [--wipe]

Requires: a running Memgraph (docker compose up -d memgraph) and an
OpenAI-compatible embeddings endpoint (docker compose up -d embeddings).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engram_cortex.autolink import auto_link_memory  # noqa: E402
from engram_cortex.db import MEMORY_TYPE_LABELS, MemgraphDatabase  # noqa: E402

# ---------------------------------------------------------------------------
# Synthetic corpus. ids are stable so the edge table below can reference them.
# ---------------------------------------------------------------------------

E = []  # (id, memory_type, importance, content, tags, foresight, perspective)


def add(mid, mt, imp, content, tags, foresight="", perspective="", tier=""):
    E.append(dict(id=mid, mt=mt, imp=imp, content=content, tags=tags,
                  foresight=foresight, perspective=perspective, tier=tier))


# Arc A — ingest pipeline OOM (failure -> root cause -> fix -> milestone)
add("a1", "problem", 0.85,
    "The nightly ingest backfill crashed with an out-of-memory error at 02:14. "
    "The worker process grew to 11 GB before the kernel OOM killer terminated it. "
    "Three consecutive nightly runs failed the same way, and the morning dashboard "
    "showed a 40 percent gap in freshly indexed documents. The failure was silent "
    "until the gap alert fired, which means the pipeline needs a liveness probe.",
    ["ingest", "oom", "backfill"], "Relevant when: debugging ingest failures, sizing batch workers")
add("a2", "technical", 0.7,
    "Root cause of the backfill OOM: the loader materialized the entire document "
    "corpus into a single in-memory list before chunking. Memory growth was linear "
    "in corpus size, so the job fit in RAM for months and then crossed the limit "
    "once the corpus doubled. No streaming path existed in the original loader.",
    ["ingest", "root-cause", "memory"], "Relevant when: reviewing batch job memory budgets")
add("a3", "solution", 0.9,
    "Fixed the backfill OOM by streaming the corpus in chunks of 500 documents "
    "through a bounded queue. Peak worker memory dropped from 11 GB to 900 MB. "
    "The chunk size is configurable and the queue applies backpressure so a slow "
    "indexer cannot inflate memory again. Added a regression test that asserts "
    "peak RSS stays under 1.5 GB on a synthetic 10x corpus.",
    ["ingest", "fix", "streaming"], "Relevant when: fixing memory-bound batch jobs")
add("a4", "milestone", 0.8,
    "The streaming backfill completed its first full production run in 40 minutes "
    "with zero failures. The document gap closed within one cycle and the morning "
    "dashboard returned to full coverage. This unblocked the weekly analytics "
    "rollup that had been stalled for nine days waiting on complete data.",
    ["ingest", "milestone", "backfill"])
add("a5", "insight", 0.75,
    "Batch jobs need explicit memory budgets, not implicit ones. A loader that "
    "materializes its whole input will always fail eventually as data grows; "
    "streaming with backpressure converts a cliff into a dial. We now require a "
    "stated peak-memory budget in the design note of every new batch job.",
    ["patterns", "memory", "batch"], "",
    "The OOM was predictable in hindsight — the design never named a memory budget.")

# Arc B — embedding migration (mixed dimensions)
add("b1", "problem", 0.85,
    "Recall quality collapsed right after the embedding model swap: hybrid search "
    "returned unrelated documents for queries that used to work. Investigation "
    "showed the vector index silently skipped half the corpus, and BM25 was the "
    "only channel still returning sensible hits for exact-term queries.",
    ["embeddings", "recall", "migration"], "Relevant when: recall regresses after a model change")
add("b2", "technical", 0.7,
    "Root cause of the recall collapse: the new model emits 4096-dimensional "
    "vectors while the old index still held 1024-dimensional vectors. The vector "
    "index rejects dimension mismatches, so old nodes became invisible to the "
    "semantic channel while remaining visible to keyword search — a partial "
    " outage that looked like a ranking bug.",
    ["embeddings", "root-cause", "hnsw"])
add("b3", "solution", 0.9,
    "Resolved the mixed-dimension outage by re-embedding the full corpus with the "
    "new model and rebuilding the HNSW vector index from scratch. The rebuild ran "
    "offline against a snapshot, then swapped atomically. Recall recovered to "
    "baseline within one evaluation pass; no query-side changes were needed.",
    ["embeddings", "fix", "reindex"], "Relevant when: migrating embedding models")
add("b4", "operational", 0.7,
    "Embedding migration runbook (current): dual-write old and new vectors during "
    "the transition, rebuild the vector index offline against a snapshot, verify "
    "dimension counts match the corpus size, then swap atomically. Never mix "
    "dimensions inside one index. Keep the old index until the new one passes "
    "the frozen evalset.",
    ["embeddings", "runbook", "migration"], "Relevant when: planning an embedding model migration")
add("b5", "operational", 0.4,
    "Embedding migration note (superseded): swap the model endpoint and let the "
    "index update lazily as nodes are rewritten. This advice predates the "
    "mixed-dimension outage and is no longer safe — lazy updates leave old and "
    "new vectors coexisting in one index.",
    ["embeddings", "runbook", "legacy"])
add("b6", "insight", 0.75,
    "An embedding migration is a dual-write migration, not a config flip. The "
    "index is a derived artifact with a schema (its dimension), and changing the "
    "model changes that schema. Treat it like any other schema migration: "
    "backfill, verify, swap, keep a rollback path.",
    ["patterns", "embeddings", "migration"], "",
    "We lost a day of recall because we treated a schema change as a config change.")

# Arc C — MCP timeouts (BM25 rebuild per query)
add("c1", "problem", 0.8,
    "MCP tool calls started timing out under concurrent load: p95 latency for "
    "hybrid search climbed past 30 seconds when four clients queried at once. "
    "Single-client latency was fine, which pointed at contention rather than "
    "query complexity. Clients retried, making the pileup worse.",
    ["mcp", "latency", "timeout"], "Relevant when: search latency regresses under load")
add("c2", "technical", 0.7,
    "Root cause of the MCP timeouts: every search call rebuilt the BM25 index "
    "from the full corpus because the cache directory was misconfigured and "
    "never persisted. Under concurrency, four full-corpus TF-IDF builds ran in "
    "parallel and saturated CPU, so even cheap queries queued behind them.",
    ["mcp", "root-cause", "bm25"])
add("c3", "solution", 0.9,
    "Fixed the timeout pileup by persisting the BM25 index to a cache directory "
    "and adding a watermark delta layer: the cached snapshot serves queries "
    "immediately while post-watermark documents are indexed in memory and merged "
    "at query time. p95 under four concurrent clients dropped from 30 s to 0.4 s.",
    ["mcp", "fix", "bm25", "cache"], "Relevant when: search latency regresses under load")
add("c4", "milestone", 0.8,
    "Search latency SLO restored: p95 of 0.4 seconds sustained under a four-client "
    "load test for one hour, with the BM25 cache warm and the delta layer absorbing "
    "live writes. The retry storm disappeared once calls stopped timing out.",
    ["mcp", "milestone", "latency"])
add("c5", "decision", 0.75,
    "Decision: derived search indexes are cached artifacts with watermark-based "
    "invalidation, never rebuilt on the hot path. Any index whose build cost "
    "scales with corpus size must load from a snapshot and absorb fresh writes "
    "through a bounded delta layer.",
    ["patterns", "cache", "indexes"], "Relevant when: designing search hot paths")

# Wisdom spine (CONSOLIDATED_INTO) — community 0: resilience patterns
add("w1", "wisdom", 0.85,
    "Resilience patterns across three incidents: name the resource budget "
    "explicitly (memory, latency, index schema), make derived artifacts "
    "rebuildable offline, and absorb live change through bounded deltas. The "
    "OOM, the mixed-dimension outage, and the timeout pileup were all the same "
    "failure shape — an implicit assumption that stopped holding as the system "
    "grew.",
    ["wisdom", "patterns", "resilience"])
# Community 1 members + wisdom
add("d1", "insight", 0.7,
    "Freeze the evalset before tuning anything. An evalset that changes while "
    "you tune measures your memory of the questions, not the retriever. We "
    "snapshot the corpus and the question file together and hash both.",
    ["eval", "methodology"], "Relevant when: setting up retrieval experiments")
add("d2", "execution", 0.7,
    "Ran the association-channel A/B on the frozen evalset: arm A was plain "
    "hybrid fusion, arm B added the BM25-seeded association channel with two-hop "
    "typed traversal. Multi-hop experience recall moved from near zero to the "
    "seventies while single-hop and abstention slices stayed flat — the channel "
    "adds reach without stealing precision.",
    ["eval", "association", "ab-test"])
add("d3", "decision", 0.75,
    "Decision: graduate retrieval features only on frozen-evalset evidence with "
    "per-slice reporting. A feature that lifts one slice while regressing another "
    "stays behind its flag until the tradeoff is understood and accepted.",
    ["eval", "methodology", "graduation"])
add("w2", "wisdom", 0.85,
    "Evaluation discipline: freeze the exam, measure per slice, and graduate on "
    "evidence. Aggregate scores hide the tradeoffs that matter — a retrieval "
    "change is only an improvement when the slice it targets moves and the "
    "slices it must not touch stay put.",
    ["wisdom", "eval", "methodology"])

# Extra SUPERSEDES pair
add("e1", "operational", 0.4,
    "Deploy note (superseded): the API listens on port 8080 behind the reverse "
    "proxy and health checks hit /healthz every 30 seconds. This layout predates "
    "the TLS termination move.",
    ["deploy", "legacy"])
add("e2", "operational", 0.7,
    "Deploy note (current): the API listens on port 8443 with TLS terminated at "
    "the service, health checks hit /healthz every 10 seconds, and the reverse "
    "proxy only routes. Rollouts drain connections for 15 seconds before restart.",
    ["deploy", "tls", "runbook"], "Relevant when: deploying or debugging service endpoints")

# NEXT session chain (for the eval harness multi_hop slice)
for i, txt in enumerate([
    "Session summary: triaged the ingest gap alert and reproduced the "
    "out-of-memory crash locally with a synthetic corpus twice the production "
    "size. Profiled the loader and watched resident memory climb linearly with "
    "document count until the kernel killed the worker. Filed the loader "
    "rewrite and agreed to stream in bounded chunks rather than raise the "
    "worker memory limit, since a bigger limit only postpones the same cliff.",
    "Session summary: implemented the streaming loader with a bounded queue "
    "and backpressure so a slow indexer cannot inflate memory, added the "
    "peak-RSS regression test on a synthetic ten-times corpus, and staged the "
    "change behind a feature flag for one nightly cycle. Reviewed the chunk "
    "size default of five hundred documents and made it configurable per "
    "deployment so small machines can shrink it further.",
    "Session summary: the flagged nightly run passed with peak memory under "
    "one gigabyte; promoted the streaming loader to default and removed the "
    "old materializing path entirely. Started drafting the memory-budget "
    "design-note requirement for future batch jobs and scheduled the analytics "
    "rollup catch-up now that fresh document coverage was complete again.",
    "Session summary: investigated the recall regression report and found the "
    "dimension mismatch in the vector index: old thousand-dimension vectors "
    "coexisted with new four-thousand-dimension ones, so half the corpus was "
    "invisible to semantic search. Scheduled the offline re-embed and rebuild "
    "against a snapshot and drafted the dual-write migration runbook.",
    "Session summary: executed the embedding rebuild, swapped indexes "
    "atomically, and confirmed recall recovery on the frozen evalset before "
    "touching any ranking weights. Wrote the migration runbook, marked the old "
    "lazy-update note superseded, and added a dimension-count check to the "
    "deploy pipeline so a mixed index can never ship silently again.",
    "Session summary: profiled the MCP timeout pileup and found the per-query "
    "BM25 rebuild caused by a misconfigured cache directory. Shipped the "
    "persisted cache plus watermark delta fix, re-ran the four-client load "
    "test for an hour, and confirmed the latency service-level objective. "
    "Closed the incident and recorded the cache-invalidation decision.",
]):
    add(f"s{i+1}", "session", 0.55, txt, ["session", "lumen-dev"])

# Filler technical / general engrams (rounded corpus)
add("t1", "technical", 0.6,
    "Lumen traces agent tool calls as spans with typed attributes: tool name, "
    "duration, token cost, and outcome. Spans export over OTLP and the collector "
    "samples adaptively so a busy agent does not flood the backend.",
    ["lumen", "tracing", "otlp"])
add("t2", "technical", 0.6,
    "The metrics pipeline aggregates span outcomes into per-tool success rates "
    "and latency histograms. Alert rules fire on sustained error-rate burn rather "
    "than single failures, which keeps on-call noise low.",
    ["lumen", "metrics", "alerts"])
add("t3", "technical", 0.6,
    "Retention policy: raw spans keep 7 days, hourly aggregates 90 days, daily "
    "rollups forever. Compaction runs nightly and is idempotent, so a missed "
    "night catches up without double counting.",
    ["lumen", "retention", "storage"])
add("t4", "technical", 0.6,
    "The Lumen SDK wraps any callable with a span in one decorator and propagates "
    "context across async boundaries. It is dependency-free and safe to import in "
    "environments without the collector configured.",
    ["lumen", "sdk", "api"])
add("t5", "technical", 0.6,
    "Dashboards are defined as code: each panel is a small YAML spec rendered by "
    "the CLI, reviewed in pull requests, and versioned with the service it "
    "observes. Drift between code and dashboard is a lint failure.",
    ["lumen", "dashboards", "gitops"])
add("t6", "technical", 0.6,
    "The plugin API lets teams add custom exporters and samplers without forking "
    "the collector. Plugins load in isolated subprocesses so a crashing plugin "
    "cannot take down the pipeline.",
    ["lumen", "plugins", "architecture"])
add("g1", "general", 0.5,
    "Contributors prefer small pull requests with a stated test plan; the "
    "maintainers review within two business days. Design notes precede code for "
    "anything that touches the storage or search hot path.",
    ["community", "process"])
add("g2", "general", 0.5,
    "The project roadmap is public and refreshed monthly. Items carry an owner "
    "and a target milestone; stale items are archived rather than left to rot "
    "in the backlog.",
    ["community", "roadmap"])
add("m1", "milestone", 0.8,
    "Lumen 1.0 released: stable span schema, documented plugin API, and a "
    "compatibility promise across minor versions. The release post walked "
    "through the three incident lessons that shaped the storage design.",
    ["lumen", "release", "milestone"])
add("m2", "milestone", 0.75,
    "The observability stack passed its first external audit: retention, "
    "access controls, and export paths all matched the documented design. The "
    "auditors flagged only dashboard drift, which the lint rule now catches.",
    ["lumen", "audit", "milestone"])
add("k1", "knowledge_reference", 0.6,
    "Reference: HNSW builds a navigable small-world graph over vectors; search "
    "greedily descends layers toward the query. Recall depends on construction "
    "parameters (M, ef) and the distance metric must match the embedding model's "
    "training objective.",
    ["reference", "hnsw", "vectors"])
add("k2", "knowledge_reference", 0.6,
    "Reference: BM25 scores term matches with saturation and document-length "
    "normalization. A TF-IDF cosine approximation is cheaper to build and behaves "
    "similarly for short queries, which is why the cortex uses it for the lexical "
    "channel.",
    ["reference", "bm25", "search"])
add("f1", "feedback", 0.55,
    "User feedback: the summary-first search responses are much easier to scan "
    "than full documents; keep progressive disclosure as the default and make "
    "full detail opt-in per query.",
    ["feedback", "ux", "search"])
add("o1", "operational", 0.6,
    "On-call runbook: when search latency alerts, first check whether the BM25 "
    "cache is warm, then check delta-layer size, then check concurrent client "
    "count. A cold cache after a deploy is the most common cause.",
    ["runbook", "oncall", "search"], "Relevant when: search latency alerts fire")
add("o2", "operational", 0.6,
    "Backup policy: graph snapshots nightly, kept for two weeks, restored into a "
    "scratch instance quarterly to prove the restore path. Embedding caches are "
    "derived and never backed up — they rebuild from the graph.",
    ["runbook", "backups", "graph"])
add("p1", "problem", 0.6,
    "Open problem: the delta layer grows unbounded during long write bursts "
    "because the snapshot rebuild is manual. We need a scheduled compaction "
    "trigger that folds the delta into the snapshot without blocking queries.",
    ["open-problem", "bm25", "compaction"])
add("n1", "notification", 0.4,
    "Notification: the embeddings endpoint will move to a larger context window "
    "next month; long documents will stop being truncated at the character "
    "budget. Re-embedding is not required — dimensions are unchanged.",
    ["notification", "embeddings"])
add("sol1", "solution", 0.7,
    "Solved the dashboard drift problem by generating panels from the same YAML "
    "specs the CLI renders, with a CI check that fails on any hand-edited panel. "
    "Drift incidents dropped to zero over the following quarter.",
    ["fix", "dashboards", "gitops"])
add("br1", "breakthrough", 0.9,
    "Breakthrough: seeding graph traversal from pure BM25 hits instead of hybrid "
    "fusion scores recovered multi-hop recall that the vector-dominant pool "
    "could not reach. The lexical channel finds the chain entry; typed edges "
    "carry recall the rest of the way.",
    ["search", "association", "breakthrough"], "",
    "The fix was not better ranking — it was a second door into the candidate set.")
add("ex1", "execution", 0.6,
    "Executed the quarterly restore drill: restored last night's graph snapshot "
    "into a scratch instance, rebuilt the BM25 cache, and ran the frozen evalset. "
    "Restore-to-recall took 18 minutes end to end.",
    ["drill", "backups", "eval"])
add("dec1", "decision", 0.7,
    "Decision: keep Kafka optional. The graph is the system of record; event "
    "publishing is a fan-out convenience for downstream consumers and must never "
    "sit on the write path's critical section.",
    ["architecture", "kafka", "decision"])
add("ins1", "insight", 0.7,
    "Foresight tags pay off at retrieval time: engrams annotated with 'relevant "
    "when' scenarios surface just-in-time during planning, while untagged engrams "
    "wait for explicit queries. Tagging is cheap; recall timing is the payoff.",
    ["foresight", "patterns", "recall"])

# Arc K — pre-training technique knowledge (CC0, adapted from pretrain-index.org;
# original scientific credit to the cited authors). These showcase epistemic-tier
# tagging: replicated controlled results are T1, our own single A/B is T2, and an
# untested conjecture is T5 — so recall can tell measurement from lore from guess.
add("pt1", "insight", 0.8,
    "Continual pre-training without catastrophic forgetting: mix a small replay "
    "buffer (~5% of the original pre-training data) with explicit learning-rate "
    "re-warming and re-decaying. Matches from-scratch retraining across 405M-10B "
    "scale at a fraction of the compute; a 2026 time-incremental study kept a "
    "13-task macro-average within 0.01 of base across six open-weight models. "
    "Adapted from pretrain-index (Ibrahim et al. 2024).",
    ["pretraining", "continual", "replay", "embedder", "fine-tuning"],
    "Relevant when: domain-adapting or LoRA-fine-tuning an embedder/model and you "
    "must avoid forgetting general capability", tier="T1")
add("pt2", "insight", 0.8,
    "Embedding-space deduplication + prototype diversification (D4 / SemDeDup): "
    "K-means over embeddings removes near-duplicate paraphrases that MinHash "
    "misses, and prototype-based diversification spreads the candidate pool across "
    "clusters (~20% pre-training efficiency gain). Directly applicable to recall: "
    "diversifying the candidate pool stops near-duplicate noise from crowding out "
    "the gold result. Adapted from pretrain-index (Tirumala et al., NeurIPS 2023).",
    ["dedup", "diversification", "recall", "embeddings", "d4"],
    "Relevant when: recall surfaces topical near-duplicates instead of the distinct "
    "gold answer", tier="T1")
add("pt3", "insight", 0.7,
    "SoftDedup down-weights repetitive items by an n-gram 'commonness' score "
    "instead of deleting them outright (>=26% fewer steps to baseline perplexity). "
    "Same philosophy as archive-never-delete: demote redundancy, don't destroy it. "
    "Adapted from pretrain-index (He et al., ACL 2024).",
    ["dedup", "softdedup", "lifecycle", "downweight"],
    "Relevant when: pruning redundant memories without irreversible deletion", tier="T1")
add("pt4", "insight", 0.7,
    "Muon optimizer: fast BF16 Newton-Schulz orthogonalization of the momentum "
    "update for 2D hidden matrices (AdamW retained for 1D params and embeddings), "
    "giving ~1.5-2x compute efficiency over AdamW. Note the caveat for embedder "
    "work: Muon targets 2D hidden weights, so a fine-tune dominated by "
    "embedding/projection layers sees limited benefit. Adapted from pretrain-index "
    "(Jordan modded-nanogpt; Moonshot Moonlight).",
    ["optimizer", "muon", "training", "efficiency"],
    "Relevant when: choosing an optimizer for a training run with 2D hidden matrices",
    tier="T1")
add("pt5", "insight", 0.75,
    "Domain-tuned embedder result (our own, single controlled A/B): fine-tuning a "
    "Qwen3-Embedding model on (query, gold, hard-negative) triples with last-token "
    "pooling and the retrieval query prompt lifted single-hop recall@10 from ~37 to "
    "~71 on a held-out eval, with no regression on chain recall. One A/B run, not "
    "yet replicated — hence T2, not T1.",
    ["embedder", "lora", "recall", "hard-negatives", "last-token-pooling"],
    "Relevant when: improving embedder precision for hybrid recall", tier="T2")
add("pt6", "insight", 0.5,
    "Untested conjecture: adding prototype-diversification (D4-style) on top of the "
    "domain-tuned embedder might lift multi-hop recall further by de-clustering the "
    "association candidate pool. This has NOT been measured yet — it is a hypothesis "
    "to test, tagged T5 so recall treats it as tentative rather than established.",
    ["hypothesis", "diversification", "multi-hop", "untested"],
    "Relevant when: planning the next recall-precision experiment", tier="T5")
add("pt7", "insight", 0.7,
    "Closed-form scaling laws predict the optimal AdamW peak learning rate eta(N,D) "
    "and global batch size B(D) as power laws from small-scale sweeps, validated "
    "across 3,700+ models to within ~0.09% of exhaustive grid search — without a "
    "full muP rewrite. Adapted from pretrain-index (Step Law, 2024).",
    ["scaling-laws", "learning-rate", "batch-size", "training"],
    "Relevant when: sizing learning rate and batch for a new training run", tier="T1")

# ---------------------------------------------------------------------------
# Typed synapses. edu_phase markers match the eval/learning tools:
#   2 = causal-mining family, 3 = consolidation spine.
# ---------------------------------------------------------------------------

EDGES = [
    # Arc A
    ("a1", "CAUSED_BY", "a2", 2), ("a1", "RESOLVED_BY", "a3", 2),
    ("a3", "CAUSED", "a4", 2), ("a5", "CAUSED_BY", "a1", 2),
    # Arc B
    ("b1", "CAUSED_BY", "b2", 2), ("b1", "RESOLVED_BY", "b3", 2),
    ("b3", "CAUSED", "b4", 2), ("b4", "SUPERSEDES", "b5", 2),
    ("b6", "CAUSED_BY", "b1", 2),
    # Arc C
    ("c1", "CAUSED_BY", "c2", 2), ("c1", "RESOLVED_BY", "c3", 2),
    ("c3", "CAUSED", "c4", 2), ("c5", "CAUSED_BY", "c1", 2),
    # extra supersede pair
    ("e2", "SUPERSEDES", "e1", 2),
    # wisdom spine (community 0 and 1)
    ("a5", "CONSOLIDATED_INTO", "w1", 3), ("b6", "CONSOLIDATED_INTO", "w1", 3),
    ("c5", "CONSOLIDATED_INTO", "w1", 3),
    ("d1", "CONSOLIDATED_INTO", "w2", 3), ("d2", "CONSOLIDATED_INTO", "w2", 3),
    ("d3", "CONSOLIDATED_INTO", "w2", 3),
    # NEXT session chain
    ("s1", "NEXT", "s2", 0), ("s2", "NEXT", "s3", 0), ("s3", "NEXT", "s4", 0),
    ("s4", "NEXT", "s5", 0), ("s5", "NEXT", "s6", 0),
    # pathway flavor for the graph tools
    ("a3", "SOLUTION_CHAIN", "c3", 0), ("b3", "SOLUTION_CHAIN", "a3", 0),
    ("br1", "WISDOM_BRIDGE", "w1", 0), ("d2", "TECHNICAL_SYNAPSE", "br1", 0),
    ("m1", "MILESTONE_PATHWAY", "m2", 0), ("a4", "MILESTONE_PATHWAY", "m1", 0),
    ("k1", "NEURAL_SIMILAR", "b2", 0), ("k2", "NEURAL_SIMILAR", "c2", 0),
]

COMMUNITY = {**{m: 0 for m in ["a1", "a2", "a3", "a4", "a5", "b1", "b2", "b3", "b4", "b5", "b6",
                                "c1", "c2", "c3", "c4", "c5", "w1"]},
             **{m: 1 for m in ["d1", "d2", "d3", "w2", "br1", "ex1", "ins1"]},
             **{m: 2 for m in ["t1", "t2", "t3", "t4", "t5", "t6", "sol1", "m1", "m2"]}}

MENTIONS = [  # (memory_id, entity)
    ("a1", "Lumen"), ("a3", "Lumen"), ("b3", "HNSW"), ("b2", "HNSW"),
    ("c3", "BM25"), ("c2", "BM25"), ("k1", "HNSW"), ("k2", "BM25"),
    ("b3", "llama.cpp"), ("n1", "llama.cpp"), ("o2", "Memgraph"), ("dec1", "Kafka"),
    ("t1", "Lumen"), ("m1", "Lumen"),
]


def embed_batch(texts: list[str], url: str, model: str, key: str) -> list[list[float]]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{url}/v1/embeddings",
        data=json.dumps({"model": model, "input": texts}).encode(),
        headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read())
    return [item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wipe", action="store_true", help="clear the target graph first (demo only)")
    args = ap.parse_args()

    uri = os.environ.get("MEMGRAPH_URI", "bolt://localhost:7687")
    user = os.environ.get("MEMGRAPH_USER", "memgraph")
    password = os.environ.get("MEMGRAPH_PASSWORD", "memgraph")
    emb_url = os.environ.get("EMBEDDINGS_URL", "http://localhost:8082")
    emb_model = os.environ.get("EMBEDDING_MODEL", "qwen3-embedding")
    emb_key = os.environ.get("EMBEDDINGS_API_KEY", "")

    protected = os.environ.get("ENGRAM_PROTECTED_URI", "")
    if args.wipe and protected and protected in uri:
        print("REFUSED: --wipe against ENGRAM_PROTECTED_URI", file=sys.stderr)
        return 3

    db = MemgraphDatabase(uri, username=user, password=password)
    if args.wipe:
        db.execute_query("MATCH (n) DETACH DELETE n")
        print("wiped target graph")

    # 1. Embeddings (batched)
    print(f"embedding {len(E)} engrams via {emb_url} ...")
    vectors: list[list[float]] = []
    for i in range(0, len(E), 8):
        vectors.extend(embed_batch([e["content"][:4000] for e in E[i:i + 8]],
                                   emb_url, emb_model, emb_key))
    dim = len(vectors[0])
    print(f"embeddings: {len(vectors)} x {dim}-dim")

    # 2. Indexes: property index + native HNSW vector index
    db.execute_query("CREATE INDEX ON :Memory(memory_id)")
    try:
        db.execute_query("DROP VECTOR INDEX memory_embedding_idx")
    except Exception:
        pass
    db.execute_query(
        'CREATE VECTOR INDEX memory_embedding_idx ON :Memory(embedding) '
        f'WITH CONFIG {{"dimension": {dim}, "capacity": 10000, "metric": "cos"}}')
    print("vector index memory_embedding_idx created")

    # 3. Nodes
    base = datetime.now(timezone.utc) - timedelta(days=60)
    for i, (e, vec) in enumerate(zip(E, vectors)):
        ts = (base + timedelta(days=i, hours=i % 7)).isoformat(timespec="seconds")
        labels = ":".join(MEMORY_TYPE_LABELS.get(e["mt"], ["Memory", "Engram"]))
        preview = e["content"][:100] + ("..." if len(e["content"]) > 100 else "")
        db.execute_query(f"""
            CREATE (m:{labels} {{
                memory_id: $mid, content: $content, memory_type: $mt,
                importance: $imp, q_value: $imp, foresight: $foresight,
                perspective: $perspective, context_tags: $tags,
                timestamp: $ts, created_at: $ts, content_preview: $preview,
                source: 'demo_seed', access_count: 0,
                epistemic_tier: $tier,
                community_id: $cid, token_cost: $tok,
                embedding: $vec, neural_embedding: $vec,
                neural_embedding_model: $model, neural_embedding_dimensions: $dim
            }})""",
            mid=e["id"], content=e["content"], mt=e["mt"], imp=e["imp"],
            foresight=e["foresight"], perspective=e["perspective"], tags=e["tags"],
            tier=e.get("tier", ""),
            ts=ts, preview=preview, cid=COMMUNITY.get(e["id"], -1),
            tok=int(len(e["content"]) * 1.3), vec=vec, model=emb_model, dim=dim)
    print(f"created {len(E)} engrams")

    # 4. Typed synapses
    for src, rel, dst, phase in EDGES:
        db.execute_query(f"""
            MATCH (a:Memory {{memory_id: $s}}), (b:Memory {{memory_id: $d}})
            CREATE (a)-[r:{rel} {{confidence: 0.9, method: 'demo_seed',
                                  edu_phase: $phase, created_at: datetime()}}]->(b)""",
            s=src, d=dst, phase=phase)
    print(f"created {len(EDGES)} typed synapses")

    # 5. Entities + MENTIONS
    for _, ent in MENTIONS:
        db.execute_query("MERGE (e:Entity {name: $n})", n=ent)
    for mid, ent in MENTIONS:
        db.execute_query("""
            MATCH (m:Memory {memory_id: $m}), (e:Entity {name: $n})
            MERGE (m)-[:MENTIONS]->(e)""", m=mid, n=ent)
    print(f"created {len(set(e for _, e in MENTIONS))} entities + {len(MENTIONS)} MENTIONS edges")

    # 6. Semantic auto-links via the vector index
    linked = 0
    for e, vec in zip(E, vectors):
        linked += auto_link_memory(e["id"], vec, db.driver)
    print(f"auto-linked {linked} SEMANTIC_SIMILARITY edges")

    # 7. Degree-based PageRank proxy (stand-in for MAGE pagerank)
    db.execute_query("""
        MATCH (m:Memory)
        OPTIONAL MATCH (m)-[r]-()
        WITH m, count(r) AS deg
        SET m.degree_centrality = deg
        WITH max(deg) AS mx
        MATCH (m2:Memory)
        SET m2.pagerank_score = (coalesce(m2.degree_centrality, 0) + 1.0) / (mx + 1.0)""")

    # 8. BM25 index
    from engram_cortex.search.hybrid_search import HybridSearchEngine
    eng = HybridSearchEngine(neo4j_uri=uri, neo4j_user=user, neo4j_password=password,
                             embeddings_url=emb_url, embedding_model=emb_model)
    eng._build_bm25_index("memory")
    stats = eng.get_statistics("memory")
    eng.close()

    counts = db.execute_query(
        "MATCH (n:Memory) RETURN count(n) AS engrams")
    edges = db.execute_query("MATCH ()-[r]->() RETURN count(r) AS edges")
    db.close()
    print(f"SEED-DONE engrams={counts[0]['engrams']} edges={edges[0]['edges']} "
          f"bm25_docs={stats['bm25']['document_count']} vocab={stats['bm25']['vocabulary_size']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())