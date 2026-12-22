TITLE:
Show HN: Engram-cortex – Graph-native agent memory where recall is association, not similarity

URL:
https://github.com/jmm2020/engram-cortex

BODY:

I built a memory system for AI agents around a bet: recall is association, not
just similarity. Most agent memory does vector lookup over stored chunks. That
finds things that *look like* the query, but it misses the causal thread — why
something happened, what fixed it, what superseded it. engram-cortex stores
memories as engrams in a graph (Memgraph) wired by typed synapses (CAUSED_BY,
RESOLVED_BY, SUPERSEDES, semantic similarity), and recall walks those edges, not
just the nearest neighbors. It's MIT, local-first, served over MCP.

The part I'd most want feedback on is that we measured everything and several of
our own assumptions turned out wrong:

- Fine-tuning the embedder mattered more than the retrieval algorithm. A LoRA
  fine-tune of Qwen3-Embedding-8B on our domain took single-hop recall from 37 to
  71 (overall 73→83). The biggest lever wasn't a fancier search — it was the
  representation. We also found the serving path silently broke it: mean pooling
  instead of last-token collapsed cosine from 0.998 to 0.252. The recipe + pitfalls
  are in docs/EMBEDDER_FINE_TUNING.md.

- "Priming" the model with task-relevant prior art grounds it against confabulation.
  In a blind A/B, injecting associated prior memories lifted factual accuracy and
  corrected invented answers (a model confidently saying "mean pooling" corrected
  to "last-token"). On a weak 3B edge model the effect was larger (+0.25) than on a
  strong 30B (+0.14) — the weaker the model, the more grounding pays.

- But priming is NOT a fact-delivery mechanism. We tried to use it for exact lookup
  and it failed: semantic neighbors surface topical context, not the pinpoint fact.
  Exact lookup belongs to BM25. We falsified our own hypothesis and kept priming in
  its real niche (grounding), not the one we wanted.

- The fix that actually moved the needle was unglamorous: keyword anchoring missed
  relevant memories, and a blind 420-char snippet truncated the answer away.
  Embedding-augmented anchoring + answer-aware snippet extraction lifted accuracy
  0.2→0.45 and doubled gold coverage. Sometimes the win is plumbing, not architecture.

Distinctive bits, if you want to poke at them:
- Associative priming: task-targeted prior art injected to ground the model.
- Boundary-aware priming: each engram carries a "foresight" (relevant-when) field,
  injected as an APPLY WHEN condition so a lookalike task doesn't inherit the wrong
  answer (the "Skill Imitation Trap" from the BASM paper).
- Usage-rate lifecycle: prune by opportunity-relative recall rate (loads / searches
  available), not age — borrowed from AutoHarness's skill lifecycle, adapted to an
  episodic graph. Archive candidates are review-gated; nothing auto-deletes.
- Hebbian edge plasticity, bi-temporal validity, multi-agent shared memory over MCP.

It's complementary to the procedural-skill systems (AutoHarness, Voyager learn
how-to; this remembers what-happened and what's-true) and to Mem0/Zep (the README
has an honest feature matrix). The whole stack runs locally with Docker Compose;
the demo corpus is synthetic.

I'd genuinely like critique on the association-channel scoring (seed_BM25 × decay^hop)
and whether opportunity-relative pruning is the right signal vs. something simpler.
Happy to share the eval harness and the A/B raw data.