# Boundary-aware priming

Task-targeted prior art via the association graph, made **state-conditioned** so the
model applies it conditionally — not unconditionally.

## The Skill Imitation Trap
Retrieving prior art / skills from past successes can *raise wrong-answer confidence*
on lookalike tasks that need a different answer (BASM, EMNLP 2026 findings: +47%
wrong-tool margin). Unconditional action templates are the cause: a task that
*resembles* a past success inherits its answer even when the situation differs.

Example: a query about the **embedder** port primes the **chat-model** port memory
(both are "ports"). Unconditional injection boosts the chat answer (port 8000) for a
question whose answer is the embedder port (8001).

## The fix: surface the applicability boundary
Each engram carries a `foresight` field ("Relevant when: ..."). That **is** a boundary
condition. Priming surfaces it and injects each item as:

```
- <title> (via <edge>, relevance <score>)
  APPLY WHEN: <foresight>
  > <snippet>
```

The consuming model sees *when* the prior art applies and suppresses the
lookalike-but-inapplicable case. Items without foresight get a generic
"verify this applies before relying on it" cue.

## Pipeline (no LLM gate)
keyword anchors → typed association edges → embedding-relevance filter →
optional **soft boundary gate**. The gate demotes (does not suppress) items whose
foresight scope shares no keyword with the task — state-conditioned ranking without
an LLM call, so no contention with a resident chat slot.

```bash
python -m engram_cortex.priming "what port is the embedder served on" --gate
```

## Validated niche
Priming is a **grounding / anti-confabulation** aid (anchors the model to real cortex
facts), not an exact-fact delivery mechanism — short snippets truncate facts buried
deep in memories; specific numeric lookup belongs to the search channel. Measure it
as grounding, not fact Q&A.

## Measure with trap probes
A/B boundary-aware vs unconditional priming on **lookalike trap probes** (related
memory, different correct answer). Metric: does boundary-awareness cut the
wrong-confabulation rate? If it doesn't help or hurts grounding, revert.