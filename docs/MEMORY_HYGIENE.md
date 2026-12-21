# Memory hygiene: capture signal, prune telemetry, ground recall

A synaptic memory cortex accumulates nodes from many sources. Not all of them are
worth recalling. This guide captures the discipline that keeps recall high-signal.

## Capture at the source, not after the fact

The highest-value memory is written **at the moment of decision**, with intent and
context: what was decided, why, what it foresaw, the evidence. A deliberate engram
carries that structure natively.

Raw-store-then-summarize (capture full transcripts, then run a summarizer to "extract
memories") is largely **redundant** when you already engram at the source:
- A post-hoc summary must *guess* what mattered; it re-derives a lossier version of an
  engram you already have.
- Summarizing conversational connective tissue ("let me check…", "still computing…")
  produces plausible-sounding summaries of **noise**, with confabulation risk, stored
  as if verified.
- The narrow exception is a session where something valuable happened but was *not*
  engrammed — better fixed by the capture discipline than by mining transcripts afterward.

## Classify nodes: signal vs telemetry

Periodically classify stored nodes by content, not just label. A useful split:

| Signal (keep, link) | Telemetry (prune) |
|---|---|
| decisions, insights, milestones | "job X finished completed" heartbeats |
| task completions with substance | session-flush / "context auto-flushed" stubs |
| genuine failures **with root cause** | raw tool-use captures ("Bash tool used…") |
| domain facts | file-edit logs, 0-turn session-end stubs |

Telemetry is often **heavily connected** (auto-linked to everything), so its edge mass
pollutes association traversal far beyond its node count. Pruning verified-redundant
telemetry (with a backup + explicit authorization) and **linking stranded signal** into
the association graph measurably cleans recall.

Before pruning "duplicates", **measure redundancy** (e.g. nearest-neighbor embedding
cosine). Mirrors of external decisions are often the *only* cortex record of those
decisions — unique, not redundant. Assume nothing; check.

## Associative priming: grounding, not fact delivery

Surfacing task-relevant prior art before solving (keyword anchors -> typed association
edges -> embedding-relevance filter, no LLM gate to avoid contending with the chat
slot) has a **validated niche: grounding / anti-confabulation**. It anchors the model
to real cortex facts (e.g. a correct port instead of a confidently confabulated one).

It is **not** a reliable exact-fact-delivery mechanism:
- Fixed-length snippets truncate facts buried deep in long memories.
- Specific numeric lookup belongs to the **search/retrieval channel**, which is built
  for it.

Benchmark priming on grounding and approach-informed tasks, not fact Q&A. Inject
content snippets (not just titles — a title is a pointer, not a fact), label recalled
text as DATA not instructions, and cache per query.

## Measure assumptions; they are usually wrong

Recurring lesson from building this cortex: every "failure" diagnosed against reality
changed the answer.
- A temporal-recall "failure" was **inverted eval labels**, not the system.
- A multi-hop "limit" was **evalset design** (symmetric siblings), not search.
- A priming "failure" was **noise + the wrong benchmark**, not the mechanism.
- "Redundant" mirrors were **unique signal**.

Instrument, run the A/B, read the actual outputs, and let the measurement decide.