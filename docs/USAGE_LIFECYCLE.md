# Usage-rate lifecycle

Prune genuinely-unused memories by **recall rate**, not absolute age. Borrowed from
AutoHarness's skill lifecycle and adapted to an episodic/semantic graph.

## The problem with absolute heat + wall-clock decay
A memory recalled 10× over 1000 available searches (1%) is colder than one recalled
5× over 20 searches (25%) — absolute counts can't tell these apart. And wall-clock
decay penalizes a closed laptop: idle time ages memories out even though nothing
had the *opportunity* to recall them.

## Opportunity-relative rate
- A single global counter (`Meta.search_count`) increments once per search — O(1),
  no per-memory-per-search writes.
- Each memory records `created_at_search` at creation (existing corpus backfills to 0).
- `opportunity = search_count - created_at_search`.
- `rate = usage_heat / max(opportunity, 1)`.

**Load vs view.** `usage_heat` (a LOAD) = returned in top-k results (adherence).
`view_count` (a VIEW) = read in detail (recall value, not adherence). Keep them
separate — a memory viewed but never loaded still has evidence of value.

## Structured lifecycle
- **Probation:** `opportunity < MIN_OPPORTUNITIES` (default 50) → exempt. New memories
  get a fair sample before they can be counted against a cap or evicted.
- **Graduation review:** mature AND never loaded AND never viewed → archive *candidate*.
  No evidence of use ≠ evidence of no use; surface for review.
- **Capacity contention:** only when the mature pool exceeds `CAP` do the lowest-rate
  excess become candidates — contention is the only death.

## Archive, never delete
The pass produces **candidates with evidence** (rate, opportunity, load/view counts);
it does not auto-delete. A human reviews the sample; archiving sets `_archived`
(revivable), marker-scoped `edu_job='usage_lifecycle'` + snapshot for reversibility.

## The prerequisite
The rate signal needs **real recall traffic** to mean anything. A fresh counter has
no history; probation + min-opportunities force accumulation before any pruning.
Run normal usage (or an eval harness) to generate loads first.

```bash
python -m engram_cortex.lifecycle report --min-opportunities 50 --cap 20000
```

## Measure before adopting
Archive candidates on a pilot, run your recall eval **before and after** — recall must
hold. If pruning cold-by-rate nodes drops recall, the signal is wrong; revert.