# engram-cortex

[![PyPI](https://img.shields.io/pypi/v/engram-cortex)](https://pypi.org/project/engram-cortex/)
[![Glama](https://glama.ai/mcp/servers/jmm2020/engram-cortex/badge)](https://glama.ai/mcp/servers/jmm2020/engram-cortex)
[![DOI](https://img.shields.io/badge/technical_report-10.5281%2Fzenodo.25634665-blue)](https://doi.org/10.5281/zenodo.25634665)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A synaptic memory cortex — graph-native engrams, typed synapses, hybrid recall, and Hebbian plasticity, served over MCP.**

engram-cortex is a memory system for AI agents built on a graph database
(Memgraph). Memories are **engrams**: nodes with content, type, importance,
an embedding, foresight ("relevant when…"), and perspective. Memories are
wired together by **typed synapses** — semantic similarity, causal chains
(`CAUSED_BY` / `RESOLVED_BY` / `SUPERSEDES` …), consolidation spines, and
entity mentions. Recall is **hybrid**: BM25 + vector fusion, plus a dedicated
**association channel** that seeds from pure BM25 hits and walks typed causal
edges, scored `seed_BM25 × decay^hop`. Synapses exhibit **Hebbian plasticity**:
edges that participate in successful recall strengthen; unused edges decay.

Everything is served over a stdio **MCP server** (14 tools), and the whole
stack runs locally with Docker Compose. Kafka event fan-out is optional and
off by default.

> Extracted and genericized from a private working agent-memory system.
> The demo corpus in `examples/` is entirely synthetic.

---

## How it compares

The agent-memory landscape splits into **procedural** skill learners (AutoHarness,
Voyager), **episodic/semantic** memory layers (Mem0, Zep, A-MEM, MemoryBank),
**retrieval** frameworks (HippoRAG), and full **agent frameworks** with memory
(Letta/MemGPT). engram-cortex is an episodic/semantic **graph** memory whose
distinctive bet is that *recall is association, not just similarity* — and that
memory should be **grounded, bounded, and pruned by use**, not hoarded.

| Capability | **engram-cortex** | Mem0 | Zep / Graphiti | Letta / MemGPT | A-MEM | AutoHarness |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| Memory kind | episodic + semantic | episodic | episodic (temporal) | episodic + core | episodic | **procedural** |
| Graph-native, typed association edges | ✓ | ◐ (graph variant) | ✓ | ✗ | ◐ (links) | ✗ (files) |
| Multi-hop causal traversal (`CAUSED_BY`/`RESOLVED_BY`) | ✓ | ✗ | ◐ | ✗ | ✗ | ✗ |
| Hybrid recall (BM25 + vector + association channel) | ✓ | ◐ | ◐ | ◐ | ◐ | ✗ (index) |
| **Associative priming** (task-targeted prior-art grounding) | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| **Boundary-aware priming** (`APPLY WHEN`, anti Skill-Imitation-Trap) | ✓ | ✗ | ✗ | ✗ | ✗ | ◐ (boundary fields) |
| **Usage-rate lifecycle** (opportunity-relative, review-gated prune) | ✓ | ✗ | ✗ | ◐ (sleep-time) | ✗ | ✓ |
| Hebbian edge plasticity (use strengthens, idle decays) | ✓ | ✗ | ✗ | ✗ | ✗ | ◐ (usage rate) |
| Bi-temporal validity / supersede precedence | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ |
| Multi-agent shared memory over MCP | ✓ | ◐ | ◐ | ◐ | ✗ | ✗ (single agent) |
| Graph-native to-do ledger (closure = status, never delete) | ✓ | ✗ | ✗ | ◐ | ✗ | ✗ |
| Domain-tuned embedder recipe (LoRA + serving pitfalls) | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Self-hosted, MIT, local-first | ✓ | ◐ (SaaS-led) | ◐ (SaaS-led) | ✓ | ✓ (research) | ✓ |

✓ core feature · ◐ partial / variant · ✗ not present. Comparison reflects each
project's public design as of late 2026; corrections welcome via issue/PR.

**Where engram-cortex is distinctive:** associative priming (inject task-relevant
prior art to *ground* the model against confabulation), boundary-aware priming
(surface each engram's `foresight` as an `APPLY WHEN` condition so lookalike tasks
don't inherit the wrong answer), and an opportunity-relative usage lifecycle that
prunes by *recall rate*, not age — all on a typed association graph with Hebbian
plasticity, shared across agents over MCP.

**Where it's complementary, not competing:** AutoHarness learns *procedural* skills
(how-to); engram-cortex remembers *episodic + semantic* engrams (what happened, what's
true). HippoRAG is a retrieval framework; Letta is a full agent framework. engram-cortex
is the memory layer you can plug into any of them via MCP. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and
[docs/MEMORY_HYGIENE.md](docs/MEMORY_HYGIENE.md) for the capture/classify/prime discipline.

---

## Quickstart

### 0. Prerequisites

- Docker (with the NVIDIA container toolkit if you want GPU embeddings;
  the CUDA image also runs on CPU — remove the `deploy:` block in
  `docker-compose.yml`)
- Python ≥ 3.11
- A GGUF embedding model in `./models/`, e.g. `Qwen3-Embedding-8B-Q4_K_M.gguf`
  (4096-dim). Any OpenAI-compatible embeddings endpoint works instead —
  just point `EMBEDDINGS_URL` at it.

### 1. Start the stack

```bash
cp .env.example .env            # optional; defaults are demo-safe
docker compose up -d memgraph embeddings
# optional Kafka fan-out:
# docker compose --profile kafka up -d
```

Memgraph listens on `bolt://localhost:7687` (demo credentials
`memgraph` / `memgraph`); the embeddings server on `http://localhost:8082`.

### 2. Install the package

```bash
python3 -m pip install -e .
# or: python3 -m pip install -r requirements.txt
```

### 3. Seed the synthetic demo cortex

```bash
python3 examples/seed_demo.py --wipe
```

Loads ~45 fictional engrams (an imaginary observability project, three
incident arcs with causal chains, wisdom spines, session chains), embeds
them through the embeddings server, creates the HNSW vector index,
auto-links `SEMANTIC_SIMILARITY` edges, and builds the BM25 index.

### 4. Recall

```bash
python3 examples/query_demo.py
# or your own query:
python3 examples/query_demo.py "why did the backfill run out of memory"
# or the CLI (installed entry point):
engram-query "what fixed the mixed-dimension outage" --association --detail full
```

`--association` enables the cortex preset: BM25-seeded association channel,
two-hop typed traversal, spine pull, quarantine filter, supersede
precedence. Watch the `[ASSOCIATION via RESOLVED_BY, hop 2, seed a1]`
provenance in the output — that result was reached by walking synapses,
not by query similarity.

### 5. Serve over MCP

```bash
python -m engram_cortex.server        # stdio MCP server
```

Example MCP client configuration:

```json
{
  "mcpServers": {
    "engram-cortex": {
      "command": "python",
      "args": ["-m", "engram_cortex.server"],
      "env": {
        "MEMGRAPH_URI": "bolt://localhost:7687",
        "EMBEDDINGS_URL": "http://localhost:8082",
        "ENGRAM_CORTEX_PRESET": "true"
      }
    }
  }
}
```

Tools: `create_memory`, `update_memory`, `hybrid_search_memories`,
`memory_search_magma`, `get_recent_memories_temporal`, `get_memory_detail`,
`get_observations`, `graph_traverse_memories`, `find_influential_memories`,
`find_community_memories`, `find_neural_pathways`, `get_memory_graph_context`,
`auto_create_predicted_links`, `get_kafka_status`.

---

## Evaluate and learn

Unit tests (pure logic, no live graph needed):

```
pip install -e ".[test]"
python -m pytest tests/ -q
```

The eval/learning methodology ships in `engram_cortex/eval/`:

```bash
# Build a frozen evalset from the corpus itself (keyword-digest questions,
# single_hop / multi_hop / temporal / abstention slices):
python -m engram_cortex.eval.harness --build --n 40 --out evalset.json

# Score the REAL retrieval path (spawns the MCP server over stdio):
python -m engram_cortex.eval.harness --score --evalset evalset.json --out baseline.json

# v2 slices (multi_hop_exp over real typed chains, spine, margin abstention):
python -m engram_cortex.eval.eval_v2 --build --out candidates.json

# Hebbian edge plasticity: reinforce synapses used in successful recall,
# decay the rest. Dry-run by default; marker-scoped and reversible.
python -m engram_cortex.eval.edge_plasticity --train evalset.json            # dry run
python -m engram_cortex.eval.edge_plasticity --train evalset.json --apply
ENGRAM_EDGE_PLASTICITY=1 engram-query "..." --association                    # reads plastic_weight
python -m engram_cortex.eval.edge_plasticity --revert

# Causal mining: deterministic scan -> LLM proposals -> reviewed apply
python -m engram_cortex.eval.mine_causal --scan --out causal_scan.jsonl
python -m engram_cortex.eval.mine_causal --extract --input causal_scan.jsonl --out proposals.jsonl
python -m engram_cortex.eval.mine_causal --apply --input proposals.jsonl

# Importance recalibration against outcome anchors (dry-run default):
python -m engram_cortex.eval.plasticity --evalset evalset.json
python -m engram_cortex.eval.plasticity --evalset evalset.json --apply

# Community consolidation into Wisdom records + CONSOLIDATED_INTO spine
# (needs a chat endpoint at LLM_URL):
python -m engram_cortex.eval.consolidate --list-communities --out curriculum.json
python -m engram_cortex.eval.consolidate --run --curriculum curriculum.json --apply

# Offline learning loop (usage heat, bi-temporal validity, edge reweighting):
python -m engram_cortex.eval.consolidation_job
```

All learning writes are **marker-scoped** (`edu_job`, `edu_phase`) and
reversible (`--revert`); everything is dry-run unless `--apply` is given.
Set `ENGRAM_PROTECTED_URI` to guard a production instance against applies.

### Domain-tuning the embedder for precise recall

Hybrid recall gets the gold into the pool, but a generic embedder often ranks near-duplicate
noise above it. Fine-tuning the embedder on `(query, gold, hard-negative)` triples teaches
discrimination — in our case study this lifted **single-hop recall@10 from ~37 to ~73** on a
held-out eval, with no regression on chain recall (the biggest precision gain we found after
rerankers, Hebbian plasticity, and model-native embeddings all failed).

```bash
# LoRA fine-tune on your own triples (bring your own data; none ships here):
python examples/fine_tune_embedder.py --base Qwen/Qwen3-Embedding-0.6B \
    --triples triples.jsonl --out ft-model
# Serve the adapter DYNAMICALLY (do NOT bake into GGUF — the tiny delta is lost to quantization):
python examples/embed_server.py --model ft-model --port 8082 --device cpu
```

See **[docs/EMBEDDER_FINE_TUNING.md](docs/EMBEDDER_FINE_TUNING.md)** for the full recipe and the
pitfalls (dynamic-vs-baked serving, last-token pooling, the query prompt, hard negatives,
pipeline validation).

### Memory hygiene and model serving

- **[docs/MEMORY_HYGIENE.md](docs/MEMORY_HYGIENE.md)** — capture signal at the source
  (engrams at decision time) rather than raw-store-then-summarize; classify signal vs
  telemetry and prune the latter; associative priming's validated
  grounding/anti-confabulation niche (not exact-fact delivery); measure assumptions.
- **[docs/MODEL_SERVING.md](docs/MODEL_SERVING.md)** — serve multiple local models behind
  one canonical port with a generic client name; the per-model chat-template **kwarg
  contract matrix** (reasoning control differs by family and a swap changes the contract);
  context sizing; safe mode swaps; measure upgrades with a fixed quality battery.
- **[docs/USAGE_LIFECYCLE.md](docs/USAGE_LIFECYCLE.md)** — prune unused memories by
  **opportunity-relative recall rate** (loads / opportunities), not absolute age;
  load-vs-view, probation → graduation → capacity contention; archive candidates for
  review, never auto-delete (borrowed from AutoHarness's skill lifecycle).
- **[docs/BOUNDARY_PRIMING.md](docs/BOUNDARY_PRIMING.md)** — make associative priming
  **state-conditioned**: surface each engram's `foresight` as an `APPLY WHEN` boundary
  to avoid the Skill Imitation Trap (lookalike tasks inheriting the wrong answer);
  optional soft boundary gate, no LLM call.
- **[docs/EPISTEMIC_TIERS.md](docs/EPISTEMIC_TIERS.md)** — tag engrams by evidence strength
  (T1 replicated measurement → T5 untested hypothesis) so recall distinguishes measurement
  from lore; promotion path + tier-surfacing for confidence calibration.

Also included:

- `engram_cortex/awareness/` — retrieval awareness layer: registry digest +
  per-question doc retrieval injected into prompts (`awareness_proxy.py` is a
  drop-in OpenAI-compatible proxy that injects it into chat requests).
- `engram_cortex/ledger.py` — graph-native to-do ledger (`add` / `list` /
  `close` / `seed`); closure is a status change + `SUPERSEDES` edge, never a
  delete.
- `engram_cortex/lifecycle.py` — opportunity-relative usage-rate lifecycle
  (`report`); archive candidates with evidence, review-gated.
- `engram_cortex/priming.py` — boundary-aware associative priming (`--gate`);
  task-targeted prior art with `APPLY WHEN` applicability boundaries.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design.

### Answerability flywheel (self-supervised writes)

Every `create_memory` quietly queues its engram (`ENGRAM_ANSWERABILITY=0`
disables). Drain it on a schedule:

```bash
engram-answerability --drain --since-days 7 --top-k 10
```

Three legs per engram — auto-generated evidence-anchored question,
prior-knowledge leak probe (no bank access; if an LLM can still recite the
record, it was generic knowledge), and a recovery probe through your own
engine (miss = unfindable). Verdicts (`good/generic/unfindable/error`)
append to `~/.engram-cortex/answerability_cache.jsonl` — the same substrate
a dedicated engram writer trains on, harvested as a byproduct of ordinary
use. Details: docs/ANSWERABILITY.md.

The full systems context — architecture, evaluation methodology, the
recall curve with its published retractions, and the falsification record —
is the technical report: **doi:10.5281/zenodo.25634665** (public PDF +
machine-readable census), mirrored in
[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

## Configuration

All configuration is env-driven — see [.env.example](.env.example). Key vars:

| Variable | Default | Purpose |
|---|---|---|
| `MEMGRAPH_URI` | `bolt://localhost:7687` | Graph endpoint (Bolt) |
| `MEMGRAPH_USER` / `MEMGRAPH_PASSWORD` | `memgraph` / `memgraph` | Demo credentials |
| `EMBEDDINGS_URL` | `http://localhost:8082` | OpenAI-compatible embeddings endpoint |
| `EMBEDDING_MODEL` | `qwen3-embedding` | Model name sent to the endpoint |
| `EMBEDDINGS_API_KEY` | *(empty)* | Optional bearer token |
| `ENGRAM_BM25_CACHE_DIR` | `.cache/bm25_cache` | Persisted BM25 index cache |
| `ENGRAM_CORTEX_PRESET` | `false` | One-switch graduated association feature set |
| `ENGRAM_EDGE_PLASTICITY` | `false` | Association scoring reads `plastic_weight` |
| `ENGRAM_LEARNING_HEAT` | `false` | Record usage heat + traversals on recall |
| `KAFKA_ENABLED` | `false` | Optional event fan-out |
| `LLM_URL` / `ENGRAM_LLM_MODEL` | `http://localhost:8080` / `local-model` | Optional LLM re-rank / mining / consolidation |

## Repository layout

```
engram_cortex/
  db.py                 Memgraph wrapper + param coercion + type->label map
  autolink.py           SEMANTIC_SIMILARITY auto-linking at write time
  server.py             stdio MCP server (14 tools)
  registry.py           merged tool schemas + dispatch
  tools_{write,search,graph,system}.py
  events.py             optional Kafka producer + event schemas
  magma.py              MAGMA intent-aware multi-graph search (arXiv:2601.03236)
  answerability.py      flywheel queue (fail-silent, enqueued by create_memory)
  answerability_probe.py  leak/recovery probes + engram-answerability CLI
  search/               BM25 retriever, hybrid fusion, enhanced engine
  eval/                 harness, eval_v2, plasticity, edge_plasticity,
                        mine_causal, consolidate, consolidation_job
  awareness/            retrieval context injection + proxy
  ledger.py             graph-native to-do ledger
  cli.py                engram-query CLI
examples/               synthetic demo corpus seed + recall demo
docs/ARCHITECTURE.md    design document
docs/EMBEDDER_FINE_TUNING.md  embedder LoRA recipe + serving pitfalls
docs/MEMORY_HYGIENE.md  capture/classify/prime discipline
docs/MODEL_SERVING.md   multi-model serving + kwarg contracts
docs/USAGE_LIFECYCLE.md opportunity-relative recall-rate pruning
docs/BOUNDARY_PRIMING.md state-conditioned priming (APPLY WHEN)
docs/EPISTEMIC_TIERS.md evidence-strength tiers (T1-T5)
```

## MCP server listing

mcp-name: io.github.jmm2020/engram-cortex

engram-cortex is listed on [Glama](https://glama.ai/mcp/servers/jmm2020/engram-cortex):

[![engram-cortex MCP server](https://glama.ai/mcp/servers/jmm2020/engram-cortex/badges/score.svg)](https://glama.ai/mcp/servers/jmm2020/engram-cortex)

Browse the server's tools and check its quality score, or test it online with
[MCP Inspector](https://glama.ai/mcp/inspector) before installing.

## Citation

If the ideas or the evaluation methodology help your work:

```bibtex
@misc{maguire2026cortex,
  author = {Maguire, John},
  title  = {Beyond the Write Path: Lifecycle, Association, and Self-Verification
            in a Production Personal Memory Domain},
  year   = {2026},
  doi    = {10.5281/zenodo.25634665},
  note   = {Technical report with public PDF and machine-readable artifacts (Zenodo)}
}
```

## License

MIT — see [LICENSE](LICENSE). Copyright 2026 John Maguire / engram-cortex contributors.