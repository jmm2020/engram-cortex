# Answerability: self-supervised engrams

The open-source answer to a question most memory systems never ask:
*was this write worth storing, and can the system actually find it again?*

## The flywheel

Every `create_memory` call silently appends its `memory_id` to a queue
(`~/.engram-cortex/answerability_queue.jsonl`, disable with
`ENGRAM_ANSWERABILITY=0`). A drain run then probes each engram three ways:

| leg | question it answers | failure it catches |
|---|---|---|
| **question generation** | what would a reader ask that this record answers? | — |
| **leak probe** | can an LLM with NO access to your memory still recite the record's key facts? | engrams that are just generic knowledge (class `generic`) |
| **recovery probe** | does your own search engine surface the engram within top-k for its own question? | write-verified-but-unfindable engrams (class `unfindable`) |

Every row lands as `good | generic | unfindable | error` in
`~/.engram-cortex/answerability_cache.jsonl`. `good` at rank 1 for your own
auto-generated question is the strongest signal a fresh memory can get.

## Usage

```bash
# drain what the server queued (typical cron/cycle line):
engram-answerability --drain --top-k 10

# sweep everything written in the last 7 days (catches pre-feature engrams):
engram-answerability --since-days 7

# specific ids, force re-probe, custom graph/embeddings endpoints:
engram-answerability --ids mem_1,mem_2 --reprobe \
    --uri bolt://localhost:7687 --embeddings-url http://localhost:8082

# match a server running with the graduated cortex preset (recommended):
engram-answerability --drain --association
```

Requirements: an OpenAI-compatible chat endpoint (`LLM_URL`,
`ENGRAM_LLM_MODEL`, optional `LLM_API_KEY`) and your embedding service
(`EMBEDDINGS_URL`) — the same endpoints the rest of the package uses.
Runs are resumable: probed ids without error are skipped until
`--reprobe`. Note that the recovery leg measures *your* deployed config:
the same engram can class `unfindable` on stock defaults while ranking 1
on a production-tuned server — catching exactly that gap is the leg's
purpose.

## Why this exists

The MemoraX W1 technical report (arXiv:2612.37536) trains dedicated memory
writers with reinforcement whose reward is downstream answerability — and
certifies its benchmarks by discarding questions that score with an *empty*
memory bank. Both moves are sound, but they need a corpus of (record,
question, verdict) triples. This flywheel manufactures them as a **byproduct
of ordinary use**: the leak leg is their §5.2.1 filter repurposed as a
write-quality gate, the recovery leg adds the lifecycle signal their
add-only scope lacks. Accumulate a few thousand rows and a LoRA/SFT pass on
your own writer becomes a scheduled maintenance job rather than a research
project — the same offline-refresh pattern by which this package's
embedding model was domain-tuned (see `docs/EMBEDDER_FINE_TUNING.md`).

## Guarantees

- **The queue never breaks a write.** `enqueue()` is fail-silent by design
  and swallowed at the call site; telemetry must not eat memories.
- **Probing never shrinks truth.** Transport errors keep the row
  (`error_kept`) and re-run on the next drain; nothing is silently dropped.
- **Nothing external.** All probes stay on your endpoints; the cache is
  plain JSONL you own.
