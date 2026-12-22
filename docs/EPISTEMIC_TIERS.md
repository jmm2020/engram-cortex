# Epistemic tiers

Tag engrams by **evidence strength** (T1–T5), so recall and priming can distinguish a
replicated measurement from practitioner lore or an untested hypothesis — "tribal
knowledge never disguised as controlled proof." Borrowed from
[pretrain-index](https://github.com/Sudhendra/pretrain-index)'s honest evidence tiers.

## Why
`importance`/`q_value` say how much a memory *matters*, not how well it's *established*.
A verified A/B result and an untested guess can carry the same importance, so a consuming
model can't calibrate confidence. An explicit tier lets recall surface evidence strength
and lets the lifecycle treat untested hypotheses differently from verified findings.

## The tiers
| Tier | Meaning | Example |
|---|---|---|
| **T1** | Replicated/verified measurement (reproduced across runs) | an embedder gain reproduced across eval runs |
| **T2** | Single controlled measurement (one A/B/eval, not yet replicated) | a priming lift measured in one A/B |
| **T3** | Production adoption, unablated (works in practice, no controlled test) | a config adopted because it works |
| **T4** | Practitioner lore / heuristic (experience, not measured) | a debugging heuristic, a rule of thumb |
| **T5** | Untested hypothesis / proposal (not yet measured) | a conjecture awaiting an experiment |

Assign by asking *what evidence backs this claim?* Default by type: breakthrough/milestone
with a measured result → T1/T2; decision/operational_lesson → T3; insight/reflection → T4;
knowledge_gap/proposal → T5.

## Usage
```python
create_memory(content="...", memory_type="breakthrough", epistemic_tier="T1")
# promote a hypothesis once measured:
update_memory(memory_id="...", epistemic_tier="T2")
```
The tier is a node property (`epistemic_tier`), optional (omit if unknown). Priming surfaces
it in the `APPLY WHEN` cue: `APPLY WHEN: <foresight> [evidence: T5 UNTESTED hypothesis —
treat as tentative]`, so the consuming model calibrates.

## Living, not static
A T5 hypothesis becomes T2/T1 once measured (`update_memory`). The lifecycle can flag stale
T5 hypotheses (untested AND unused) for review and protect T1/T2 verified findings from
rate-based pruning (high evidence value even at low recall frequency).

## Backfill (heuristic, tentative)
`python -m engram_cortex.lifecycle backfill [--apply]` classifies untagged engrams by
evidence tier using conservative strong markers (T1 "replicated across", T2 explicit
"A/B"/"blind judge", T5 "untested/unproven") plus memory_type defaults. It **skips
author-assigned tiers** and marks heuristic ones `edu_job='epistemic_tier_backfill'`.
Dry-run by default. **Caveat:** keyword markers over-match (a memory *mentioning* "A/B"
isn't necessarily a controlled result), so heuristic tiers are tentative metadata, not
ground truth — spot-check before trusting them. Author-assigned tiers are authoritative.

## Lifecycle protection
The usage-rate lifecycle (`lifecycle.py`) **excludes verified findings from rate-pruning**:
T1 (any) and author-assigned T2 (not heuristic backfill T2) are protected from graduation
candidates, so a well-established result isn't archived just because it's rarely recalled.

## Measure before weighting
Surfacing the tier is metadata; *weighting* recall by tier is a separate, measured choice.
A/B whether tier-surfacing improves confidence calibration (treat T5 as tentative, T1 as
established). If it doesn't help, keep the tag as metadata only. Surface lore, don't bury it
— T3/T4 is valuable context.