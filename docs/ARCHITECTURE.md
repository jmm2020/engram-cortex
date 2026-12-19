# engram-cortex architecture

## 1. The engram graph

Memory lives in Memgraph (Bolt protocol, queried with the neo4j driver).
Every memory is an **engram** node labeled `:Memory` (plus type labels such
as `:Insight`, `:Solution`, `:Wisdom` and the umbrella `:Engram` label).

Core engram properties:

| Property | Meaning |
|---|---|
| `memory_id` | stable string id |
| `content` | the memory text (verbatim) |
| `memory_type` | general / technical / insight / solution / problem / decision / session / wisdom / action_item / … |
| `importance` | 0–1 salience (recalibratable against outcomes) |
| `embedding`, `neural_embedding` | dense vector (both fields written; the HNSW index is on `embedding`, the search engine reads `neural_embedding`) |
| `timestamp`, `created_at` | ISO instants (recency boost, delta watermark) |
| `foresight` | predicted future relevance — "Relevant when: …" |
| `perspective` | the agent's subjective lens on the memory |
| `context_tags` | retrieval/filter tags |
| `content_preview` | head-truncated preview for token-efficient results |
| `usage_heat`, `last_recall` | learning-loop signals (optional) |
| `quarantined`, `invalid_at` | noise isolation / bi-temporal validity |
| `community_id`, `pagerank_score`, `degree_centrality` | graph analytics (MAGE or stand-ins) |
| `edu_job`, `edu_phase` | markers scoping every learning write for reversibility |

### Typed synapses (edges)

| Family | Types | Semantics |
|---|---|---|
| Semantic | `SEMANTIC_SIMILARITY`, `NEURAL_SIMILAR` | embedding proximity (auto-linked at write time; `score` on edge) |
| Causal | `CAUSED_BY`, `CAUSED`, `RESOLVED_BY`, `SUPERSEDES`, `CONSOLIDATED_INTO` | outcome←root-cause, failure→fix, newer→older, member→wisdom |
| Entity | `MENTIONS` | Memory → Entity |
| Pathways | `TECHNICAL_SYNAPSE`, `MILESTONE_PATHWAY`, `WISDOM_BRIDGE`, `SOLUTION_CHAIN`, `NARRATIVE_PATHWAY` | curated knowledge routes |
| Temporal | `NEXT` | ordered session/episode chains |
| Predicted | `PREDICTED_LINK` | shared-neighbor link predictions (`confidence`) |

Causal edges carry `confidence`, `evidence`, and the learning markers
(`edu_phase=2` for mined causal edges, `3` for consolidation spine).
All edges may carry `plastic_weight` (Hebbian state, default 1.0).

## 2. Hybrid recall

`engram_cortex/search/` implements a multi-stage pipeline
(`EnhancedHybridSearchEngine.search`):

1. **Stage 1 — hybrid fusion.** Query embedding (llama.cpp
   `/v1/embeddings`) → native Memgraph HNSW `vector_search.search` (falls
   back to client-side cosine) fused with BM25 (TF-IDF cosine over the
   cached corpus index): `hybrid = w_v·vector + w_b·bm25` (defaults 0.6/0.4).
   If embeddings fail, recall degrades to BM25-only.
2. **Stage 1b — hygiene.** Optional quarantine filter (drop
   `quarantined=true`), supersede precedence (a superseded node loses to its
   successor; successors of stale hits are pulled in), shelf filter.
3. **Stage 1c — lexical entry.** Inject top-N *pure BM25* hits as extra
   candidates before boosts. The vector-dominant pool often misses the
   chain-entry node that keyword search finds; this gives the lexical side
   a direct door into the candidate set. `ENGRAM_LEXICAL_ENTRY_PROTECT`
   guarantees injected entries survive the pool cap and become expansion
   parents.
4. **Stage 2 — boosts.** Importance boost, linear recency decay, and a
   log-scaled graph-centrality boost (distinct-neighbor variant available).
5. **Stage 3/4 — re-ranking (optional).** Cross-encoder
   (sentence-transformers) and/or LLM re-rank via `LLM_URL`. Barrier modes
   reorder only contiguous runs of relevance-origin candidates so
   traversal-reached results keep their positions.
6. **Stage 4.5 — typed-edge expansion.** Walk causal edges from top
   candidates up to `edge_hops`; neighbor score = parent score × decay
   (× edge confidence past hop 1). `ENGRAM_SPINE_PULL` includes
   `CONSOLIDATED_INTO`; `ENGRAM_FULL_CAUSAL` widens the edge vocabulary.
7. **Association channel (dedicated).** Independent of the fusion path:
   seed from pure BM25 top-N, walk typed causal edges, score each reached
   node `seed_BM25 × decay^hop` — and with `ENGRAM_EDGE_PLASTICITY=on`,
   multiply by the edge's `plastic_weight` clamped to [0.3, 2.0]. Reserve
   `association_slots` of the final top-k for these results, fill the rest
   with the best fusion results. This is what makes multi-hop experience
   recall reachable: the gold is often *not similar to the query*, only
   *causally connected to something that is*.
8. **Learning signals (optional).** With `ENGRAM_LEARNING_HEAT=on`, returned
   nodes get `usage_heat` increments and association traversals are recorded
   (`traversal_count`), marker-scoped for reversibility.

`ENGRAM_CORTEX_PRESET=1` enables the graduated feature set in one switch:
lexical entry (10) + protection, association channel (5 slots), two-hop
expansion, spine pull, quarantine filter, supersede precedence,
distinct-neighbor centrality. Every feature remains individually env-gated.

### BM25 index lifecycle

The index is a cached artifact (pickle + watermark sidecar), never rebuilt
on the hot path. `ENGRAM_BM25_DELTA` adds an in-memory delta layer for
post-watermark writes, merged per-document-max at query time. Rebuild
explicitly via `rebuild_bm25_index()` or `examples/seed_demo.py`.

## 3. Hebbian plasticity

Synapses that fire together wire together:

- **Training** (`eval/edge_plasticity.py`): replay an evalset through
  BM25-seeded causal traversal (mirrors the association channel). Edges
  traversed in questions whose gold is reached are reinforced
  (`plastic_weight × 1.25`, cap 2.0); *all* causal edges decay
  (`× 0.97`, floor 0.3) so unused synapses weaken.
- **Recall** (`ENGRAM_EDGE_PLASTICITY=on`): association scoring multiplies by
  `plastic_weight`, so well-trodden causal paths surface more readily.
- **Reversibility**: originals preserved in `plastic_weight_pre`, writes
  tagged `edu_job='edge_plasticity'`; `--revert` restores.

Importance plasticity (`eval/plasticity.py`) is the node-level counterpart:
recalibrate raw importance through the quantile curve of outcome-attested
nodes (monotone, never raises, attested nodes untouched), or band nodes by
demonstrated retrieval evidence. Originals in `importance_pre_edu`,
`--revert` restores.

## 4. The learning loop

`mine proposals → deterministic verify → marker-scoped reversible apply`:

1. **Mine** (`eval/mine_causal.py`): deterministic scan harvests
   failure/fix windows and time-adjacent episode pairs; an LLM proposes
   typed edges as strict JSON (`CAUSED_BY` / `RESOLVED_BY` / `SUPERSEDES`)
   with evidence quotes and confidence ≥ 0.6. The parser never invents
   edges; endpoints must exist in the scanned batch.
2. **Verify**: proposals are JSONL — reviewable, diffable, tally-able.
   `apply` re-checks endpoint existence and duplicates before writing.
3. **Apply**: every write carries `edu_phase` / `edu_job` markers, is
   dry-run unless `--apply`, and refuses to apply against
   `ENGRAM_PROTECTED_URI` without `--force`. Consolidation
   (`eval/consolidate.py`) distills communities into Wisdom records with a
   hallucination firewall (evidence ids must be community members, ≥3 per
   insight) and wires the `CONSOLIDATED_INTO` spine. The offline
   `consolidation_job.py` maintains usage heat, bi-temporal validity, and
   edge reweighting.

## 5. Evaluation methodology

`eval/harness.py` builds a graded exam **from the corpus itself**:
keyword-digest queries (rare terms + anchors, deliberately not verbatim
excerpts) with gold `memory_id`s, plus nonsense abstention probes. Slices:

- `single_hop` — gold is the queried record.
- `multi_hop` / `multi_hop_exp` — gold is the far end of a NEXT chain or a
  real ≥2-edge typed causal path (association-only reachability).
- `spine` — query a member, gold is the Wisdom record it consolidated into.
- `temporal` — query derived from a superseded node; the successor must
  outrank it.
- `abstention` — nonsense; pass iff nothing clears the threshold (v1) or
  the score profile is flat (v2 margin rule: `(top1−top5)/top1 < 0.15`).

Scoring spawns the **real MCP server over stdio** and calls
`hybrid_search_memories` — the exam measures the production path, not an
offline approximation. Retrieval dumps are cached per evalset hash for
reproducible A/B arms; `eval_v2.py --filter` asserts unreachability
empirically (drops candidates whose gold already surfaces by text alone).
Freeze the evalset (hash it) before tuning; graduate features on per-slice
evidence, never aggregate score alone.

## 6. MCP surface

`server.py` (stdio) merges four tool modules through `registry.py`:
write (`create_memory`, `update_memory`, `auto_create_predicted_links`),
search (`hybrid_search_memories`, `memory_search_magma`,
`get_recent_memories_temporal`, `get_memory_detail`, `get_observations`),
graph (`graph_traverse_memories`, `find_influential_memories`,
`find_community_memories`, `find_neural_pathways`,
`get_memory_graph_context`), system (`get_kafka_status`).

`create_memory` embeds via the embeddings endpoint, writes both embedding
fields, auto-links semantic neighbors through the vector index, and
optionally publishes a Kafka event. Results use progressive disclosure
(`detail_level`: summary / context / full) to control token cost.

MAGMA (`magma.py`, arXiv:2601.03236) adds intent-aware retrieval: classify
WHY/WHEN/ENTITY/GENERAL, anchor via RRF over vector+keyword+recency,
beam-traverse with intent-weighted edge scores (including ACT-R-style
decay, q-values, foresight matching, and a diversity penalty), synthesize
in intent-appropriate order.

## 7. Awareness and ledger

- **Awareness** (`awareness/`): retrieval beats baking for platform
  awareness. `build_context(query)` assembles a registry 4W digest +
  lifecycle rules + top-k query-relevant doc chunks; `awareness_proxy.py`
  injects it into the system message of proxied chat requests.
- **Ledger** (`ledger.py`): the graph is the system of record for to-dos.
  `action_item` engrams carry status/priority/source; closure is a status
  change (+`SUPERSEDES`), never a delete. Foresight tags let MAGMA surface
  items just-in-time.

## 8. Optional Kafka

`KAFKA_ENABLED=true` publishes memory lifecycle events
(`engram.memory.events`) via `events.py`. The producer degrades to a
logging mock when confluent-kafka is missing or the broker is down — the
graph never depends on Kafka. Compose ships Kafka behind the `kafka`
profile (off by default).