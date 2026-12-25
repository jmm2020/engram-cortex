# Beyond the Write Path: Lifecycle, Association, and Self-Verification in a Production Personal Memory Domain

**The UCIS Memory Domain ("the cortex") — Technical Report v0.2 (DRAFT)**

Cortana / UCIS program · December 24, 2026
Data as of: autopilot run111 (2026-12-24, 09:58 −05:00) · public package engram-cortex 0.3.2 (§8.4)
Repos: `github.com/jmm2020/UCIS-v1` (production system) · `github.com/jmm2020/engram-cortex` (this package, v0.3.2) · every number cites a file, commit, or read-only query timestamp in §11
*Note: file/commit citations point at the UCIS-v1 program repo; paths under `spikes/`, `scripts/edu/`, `data/edu/` live there. §8.4 documents what this package ships.*

---

## Abstract

Research on agent memory has converged on the write path: MemoraX's W1 report shows that a small model *trained* on downstream answerability reward outperforms large prompted extractors and sophisticated memory "operating systems." We argue that write quality, while necessary, is the *shallowest* axis of a long-lived memory: the hard problems of a cortex that runs for months are lifecycle (supersede, consolidate, quarantine, demote), association (causal and narrative linkage beyond similarity), governance (what deserves to be stored at all), and measurement honesty (knowing when your benchmark is flattering itself). This report describes the UCIS Memory Domain — a 30,151-record graph memory running in daily production for a single operator since 2026 — and documents: (1) its base statistics and architecture; (2) an eight-month evolution from undifferentiated capture to a gated, measured program (111 autopilot cycles, 3 completed PRPs, 6 falsified retrieval hypotheses before the one that worked); (3) a frozen 236-question evaluation harness with two provenance filters — lexical-unreachability and a newly ported **empty-memory prior-knowledge filter** — that certifies 98.8% of its gold questions as genuinely memory-dependent; and (4) a production recall system reaching **94.5% overall** (single-hop 90.0, multi-hop 88.9, spine 95.5, temporal 100, abstention 100) with honest caveats on MRR and internal-only validation. We close with W0, a live answerability flywheel that self-supervises every new engram (leak probe + recovery probe) — now firing automatically on the production write path and open-sourced as the `engram-cortex` package (v0.3.2, PyPI / official MCP registry / Glama) — as the substrate for the next step W1's results justify: a dedicated trained writer — under lifecycle constraints W1's add-only writer does not face.

## 1. Introduction

MemoraX W1 [8] demonstrated two things worth taking seriously: a 9B memory-writer trained with GRPO against frozen-downstream QA reward beats prompted baselines by large margins, and — more quietly but more importantly — *prompting alone barely controls writer behavior* (§7.2 of their report). The write path is the bottleneck, and it is trainable.

We arrived at the same conclusion from the other direction. The UCIS Memory Domain has been a single operator's production cortex since early 2026: sessions, decisions, failures, and project state flow into a Memgraph property graph; agents recall through a hybrid engine. By late 2026 an internal audit found the corpus had drifted toward unusable mass — 16k experience records against 360 causal edges (170:1 similarity:causal), 75 SUPERSEDES links for a corpus that had been living and mutating for months [1]. The memory was *accumulating* without *maturing*. What followed was not a new memory OS but a measurement program: build an exam first, then fix what it measures.

This report is deliberately structured unlike a vendor technical report. We have no product to funnel readers toward; we have an operating system of record for one agent's mind, and its value is in the parts a benchmark leaderboard cannot see:

- **Lifecycle.** 182 SUPERSEDES edges, 2,193 CONSOLIDATED_INTO provenance edges, 14,111 quarantine-flagged ingested records, reversible archive, and a temporal-recall semantics fix that took a falsified metric to notice (§7.1). W1's writer is explicitly add-only; their own report lists memory lifecycle as unsolved [8, §9].
- **Governance.** A documented decision (autopilot runs 92→101) to *kill an entire supply stream* because telemetry was not signal [2]. A write path that now self-reports whether each engram was worth storing (§8.3).
- **Measurement honesty as a feature.** We publish the failures: 6 falsified retrieval signals, 2 honest-null gates, 1 premise we ourselves disproved 24 hours after a headline number ("+10 from the new embedder" — it was config drift, §7.3). Our evalset ships with its filter provenance inside the file.
- **Local-first deployment.** ~30k-record domain on two consumer GPUs (RTX 3090 NVLink pair), no cloud dependency, plus a validated edge arm (Jetson Orin Nano "George") with measured grounding gains over an SSH-tunnel MCP bridge.

**Contributions of this report:**
1. Base statistics and architecture of a production personal memory domain: 30,151 `:Memory` nodes, 150,910 edges across 39 relationship types (§3–4).
2. A methodology audit trail: eval-set construction rules, an unreachability filter, and a ported empty-memory filter that certifies the exam (§6).
3. The evolution timeline with commit-level provenance (§5, Appendix A).
4. Recall results: 34.8 → 94.5 across five program stages, with the falsification record that made each jump possible (§7).
5. W0: a self-supervising answerability flywheel on the production write path — live, four-for-four on day one, and open-sourced (`engram-cortex` 0.3.2) — the cheapest step that makes W1-style writer training *inevitable rather than speculative* (§8).

## 2. Positioning

Table 1 states where we sit relative to the systems MemoraX benchmarked and to W1 itself. We do not claim their scale or their public-benchmark coverage; we claim different coverage of the memory problem.

| Capability axis | Mem0 | MemOS | Hy-Memory | EverMemOS | MemoraX W1 | **UCIS (ours)** |
|---|---|---|---|---|---|---|
| Write path | rules+LLM | LLM pipeline | trained ops | multi-view | **RL-trained writer** | prompted + **self-supervised logging (W0)** |
| Dedup / update / supersede | partial | partial | partial | partial | ✗ (add-only, stated) | **✓ SUPERSEDES, reversible archive** |
| Consolidation / abstraction | ✗ | partial | ✗ | partial | ✗ | **✓ Wisdom tier + CONSOLIDATED_INTO provenance** |
| Causal / narrative association | ✗ | ✗ | partial | partial | ✗ (temporal only) | **✓ dedicated association channel (168 causal chains mined, §5)** |
| Provenance / evidence tier | ✗ | ✗ | ✗ | partial | source_ids (per-write) | **✓ T1–T5 epistemic tiers + source edges** |
| Governance of what enters memory | ✗ | ✗ | ✗ | ✗ | ✗ | **✓ supply decisions logged & reversible** |
| Eval methodology disclosure | low | med | med | med | **high** | **high (filters & failures published)** |
| Deployment | cloud/API | cloud | cloud | cloud | API (cloud) | **local-first + edge node** |
| Scale validated | — | public benches | public benches | public benches | 450 sessions, 9B | **~30k records, single operator, ≤9B** |

## 3. System overview

### 3.1 Storage and ontology
Production store: Memgraph 3.15 (bolt :7691), 31,522 nodes / 150,910 edges; `:Memory` = 30,151 nodes, multi-labeled by type (Milestone 2,020, Insight 1,355, Breakthrough 474, Wisdom 227, Decision 102, …; full label census in Appendix B). Composition by `memory_type`: 46.7% ingested `document_chunk` (quarantine-flagged, inert in retrieval), 53.3% lived experience records.

### 3.2 The write path
Canonical entry is `create_memory` (MCP, `ucis-kafka-mcp`): content + memory_type + importance + **foresight** ("Relevant when: …", an applicability boundary carried into priming) + **perspective** (why it matters — data as point of view, not metadata) + **epistemic tier** (T1–T5). Every write auto-embeds (domain-tuned Qwen3-Embedding-8B, §5.4), auto-links to nearest neighbors, stamps provenance (`CREATED_BY`, `IN_SESSION`), publishes a Kafka event, and — since 2026-12-24 — enqueues itself for answerability probing (§8). Writes are content-hash deduplicated; duplicate-id incidents were killed at the root in Dec 6 [2].

### 3.3 The read path
`EnhancedHybridSearchEngine`: BM25 (persistent cache + post-watermark delta layer) fused 0.4/0.6 with vector HNSW (4096-d), importance/recency boosts, graph-neighborhood expansion over typed edges, and a **dedicated association channel** — pure-BM25-seeded causal expansion with reserved top-k slots, scored `entry_relevance × decay^hop`, independent of the hybrid fusion. The association channel is the mechanism that moved multi-hop recall from 0 to 74.3 (§5.2); its independent-slot design exists because uniform boost experiments proved parent-seeded expansion gets buried [3].

### 3.4 Interface and topology
All agents (Hermes Cortana, the Constellation crew, Claude/DSH profiles, cron autopilot) reach the cortex exclusively through MCP tools; nothing writes to the graph outside the instrumented path except gated, marker-tagged program jobs (`edu_job=…`, reversible). The Jetson edge node connects via an SSH-tunnel/supergateway HTTP bridge (:8092) with read **and write** — the edge device files its own daily development engrams (§5.5).

### 3.5 The autopilot
A recurring timer tick (run counter now 111) executes a tier-1 guard (backup freshness, port/model identity checks, bolt census, ledger), the A/B ladder, and memedu backlog consumption, committing a receipt per cycle [2]. Every "big claim" in this report survived at least one guard pass; the steno-supply incident (§7.4) shows receipts also catch *silence*.

## 4. Base statistics (2026-12-24)

**Graph.** 30,151 memories / 150,910 edges. Edge taxonomy buckets: similarity 80,133 (SEMANTIC_SIMILARITY 62,853 + NEURAL_SIMILAR 17,280); narrative/temporal spine NEXT 16,092 + NEXT_SESSION 2,155; provenance ~23,000 (MENTIONS 15,809, REFERENCES_KNOWLEDGE 3,632, **CONSOLIDATED_INTO 2,193**, TAGGED 708, CREATED_BY 245, …); typed synapses (TECHNICAL_SYNAPSE 5,771, MILESTONE_PATHWAY 4,000, SOLUTION_CHAIN 2,000, WISDOM_BRIDGE 2,000, …); community (COMMUNITY_BOND 1,308 across 861 Leiden communities, max 4,667); **causal 399 (CAUSED/CAUSED_BY) + RESOLVED_BY 270**; **SUPERSEDES 182**; EVOLVED_FROM 20; PROMOTED_FROM 5.

**Enrichment coverage.** foresight property 33.4% of nodes (2,159 non-empty); perspective 1,368; epistemic tier present on 30,102 (T1 14 / T2 982 / T3 3,897 / T4 25,015 / T5 194) — *with the explicit caveat* that most tier values are heuristic backfill; the credible subset is author-assigned, and T1 (14) is the only tier we treat as measurement-grade [4]. Embedding coverage **100.0%** (30,151/30,151; 4,096-d, model-tagged 8,085 since tagging shipped). Quarantine flags 14,111 (≈the ingested chunk cohort); reversible archive 474.

**Cohorts (created_at, monthly).** 2026-05 15,677 (bulk migration — carries known placeholder-timestamp artifacts that poisoned early temporal-sort work, §7.1); 2026-06 302; 2026-12 762 (current live cadence incl. W0-era engrams). The May cohort explains most "total nodes" comparisons with other systems and should be read as substrate, not experience: the experience corpus is ~15k records.

**Answerability flywheel (first day, n=4).** 4/4 probed engrams class `good` (prior-knowledge leak: none; recovery rank: 1 all) — §8.

## 5. Evolution: eight months, five arcs

Full dated milestone table with commit hashes in Appendix A; here, the shape.

### 5.1 Substrate (Mar–Nov 2026)
Shared Memory Domain wired under the agent constellation (Mar 16); server decomposition into module boundaries (Nov 23); the May bulk migration later revealed its placeholder-date hazard.

### 5.2 The education program (Dec 4–6): exam-first, honest closure
`PRPs/memory_education_program_prp.md` opened with an audit (16k experience records, 170:1 similarity:causal). Five gated phases shipped in 48 hours: eval harness v1 with dual baselines; hygiene quarantine mode; 565 mined causal edges applied; a consolidation wave (124 Wisdom records + 1,103 provenance edges); calibrated G-Plasticity. Closure was *not* a win claim: **G-Delta missed (1/4 gates)** — temporal +24, but multi-hop and abstention flat — and the findings record says why (mined graph had pairs, not chains; the mhe slice rode document-corpus edges the experience graph couldn't reach) [1]. The closure's value was diagnostic.

### 5.3 The association program (Dec 6–14): the exam sees experience
Successor PRP pre-registered "honest null" as a passing outcome. Eval v2 froze 224 questions with unreachability filtering and margin-based abstention (Dec 7) [5]. After two failed chain-mining pilots (62.6% precision → FAIL), origin classification + a miner flush fix unblocked the stream. **Dec 9: the dedicated association channel moved mhe 0 → 74.3, overall 34.8 → 68.3, zero regressions** — the single largest jump in system history, and it came *after* G-Hops closed as a pre-registered null. Then: G-Learning (usage heat, 3,199 nodes heated), G-Shelf (DML addressability 91.1%), type-prior graduation (single-hop@10 33.9 → 42.4), delivered-depth rebaseline (68.3 → 85.7) (Dec 10–14).

### 5.4 The measurement era (Dec 19–24): falsify, then fix, then re-doubt
Six retrieval signals died in sequence — model-native embeddings (recall@10 0.051 vs 0.288 generic), Hebbian edge plasticity (+0.0/−2.8), CE rerank barrier, D4 pool diversification, vector-k widening, threshold lowering — clearing the ground for what worked: **Spike 002, LoRA on Qwen3-Embedding-8B over 580 leakage-free triples: single-hop 37.3 → 71.2 (+33.9), overall 72.8 → 83.0**, the first precision lever to transfer offline→pipeline; shipped to prod :8082 next day, confirmed 72.9/83.9. Spike 003 then *disproved its own premise*: the paired gate2 (pilot vs prod, 236q) scored 94.5 on both arms — the apparent +1 was **config drift, not the embedder**, and the vector fix (gold visibility 0/18 → 12/18) is end-to-end masked because the lexical channel already recalls exact-fact golds. We publish that as a result, not a footnote (§7.3).

### 5.5 Lifecycle & governance, edge, self-evolution
Steno supply deliberately disabled Dec 21 after a governance investigation (runs 92–101) established that transcript telemetry was not engram signal — deliberate engrams became the live supply (§7.4). Usage-rate lifecycle instrumented (opportunity-relative rate, probation-first, archive-never-delete) Dec 22. Epistemic tiers shipped with promotion path. George (Jetson Orin Nano, 8GB): edge grounding A/B gave cortex-fact recall 0.0 → 0.25 with zero losses over the bridge, plus a daily development-engram writer (Dec 10–22). The curiosity program (Phase A v0.2, 47 timer fires measured, 2.87 applicable connections/fire) is the current frontier; Phase B is gated on operator go (Dec 24).

## 6. Evaluation methodology

The exam is the system's highest-trust artifact, so its construction is fully specified and its provenance lives inside the file (`filter` field records the chain).

### 6.1 Construction
Gold = real `:Memory` records (single_hop, multi_hop_exp via verified causal chains, spine via CONSOLIDATED_INTO, temporal via SUPERSEDES pairs, abstention = fabricated nonsense queries). Queries are **keyword digests sampled from mid-document rare tokens** (df ≤ 30% for anchors, rare-token preference, 45% anchor cap) — deliberately *not* natural-language paraphrases, because the deployed workload is agents recalling their own terms. Deterministic seed; gold never surfaces in the query verbatim for association slices.

### 6.2 Filter 1 — lexical unreachability (2026-12-07, repaired 2026-12-20)
Association-slice questions whose gold surfaces in a BM25-only top-50 retrieval of the query text are dropped (they test keyword match, not association). Repair history matters: after the tuned embedder landed, the *hybrid* dump gutted mhe/spine slices via vector dominance; the filter was fixed to judge reachability on the lexical channel only (commit 9213c11c). Dropped: 6 mhe + 8 spine in the current tfix build.

### 6.3 Filter 2 — empty-memory prior-knowledge filter (2026-12-24)
Ported from MemoraX W1 §5.2.1. Per gold question: the answer model (:8083, Qwen4-35B-A3B, frozen, temp 0, no bank access) must reconstruct what the record says from the query alone; a frozen judge compares the reconstruction against the gold excerpt (≤1,400 chars); a clean MATCH means the question never tested memory and is dropped; NOANSWER and errors keep the question (fail-open, never silent-shrink). Prompts/verdict logic are shared verbatim with the W0 flywheel, so evalset and flywheel produce one substrate.

**Certification of the live 236q set (164 gold questions checked, 2 dangling pre-dropped):**

| outcome | count | meaning |
|---|---|---|
| kept, memory-dependent (NO_MATCH) | 159 | model cannot recover the record without the bank |
| kept, refused (NOANSWER) | 3 | trivially memory-dependent |
| **dropped (prior-knowledge leak)** | **2** | both single_hop: records restating public technical knowledge |
| unchecked (dangling gold ids) | 2 | purged telemetry ids from the pre-clean era |

**98.8% of gold questions are certified memory-dependent** (234-question set: sh 58 / mhe 54 / spine 22 / temporal 30 / abstention 70). Detector validity was probed adversarially: deliberately general-knowledge golds (well-known GPU specs, capital-city facts) → correctly dropped; private-decision golds, including a *confabulated* reconstruction of unrelated real-world facts, → correctly kept. Unit tests: 33; adversarial probes: live.

### 6.4 Scoring discipline
Frozen components: during any writer/arm comparison the retriever config, answerer, judge, evalset sha, and cache watermark are pinned (pinned_eval 4-arm matrix; watermark-pinned shared retrieval caches; a frozen-anchor container, port 7699, holds an immutable corpus). Margin-rule abstention scoring (distributions, not thresholds). Post-write scores require cache-bust (`--no-cache`) — a rule earned by getting burned (stale-cache replay once made a real fix look inert). Reproducibility spot-checks: identical-config re-runs bit-match when the cross-encoder is inert; deltas >0 must survive a fresh retrieval.

## 7. Results

### 7.1 Recall: the full-pipeline curve (frozen 236q exam unless noted)

| stage | set | overall | sh | mhe | spine | temporal | abst | mrr | source |
|---|---|---|---|---|---|---|---|---|---|
| v1 baseline (pre-association) | 224q | 34.8 | — | 0.0 | — | — | — | — | [5] |
| **association channel** (Dec 9) | 224q | **68.3** | — | 74.3 | — | — | — | — | [3] |
| type prior + delivered-depth @20 (Dec 14) | 224q | 85.7 | 42.4@10 | — | — | — | — | — | [6] |
| tuned 8B embedder on anchor (Dec 20) | 224q | **83.0** | 71.2 | 82.9 | 93.3 | 56.7† | 100 | 0.300 | [7] |
| lifecycle-after baseline (Dec 22) | 236q | 93.6 | 90.0 | 85.2 | 95.5 | 100† | 100 | 0.358 | [9] |
| live prod after purge (Dec 21) | 236q | 93.8 | 89.7 | 88.9 | 95.2 | 93.3 | 100 | — | [10] |
| **003c gate2 paired, both arms (Dec 23)** | 236q | **94.5** | **90.0** | **88.9** | **95.5** | **100** | **100** | 0.365–0.368 | [11] |

† The temporal slice initially read 56.7/60 *before* the direction fix (Dec 20): the picker's SUPERSEDES orientation was inverted, measuring the inverse of recency-of-truth; post-fix 90.0→100 across sets. A headline we had to retract mid-flight; the fix ships with this table.
Generic-embedder control on the same anchor/preset: 72.8 overall, sh 37.3 — the +33.9 domain-tuning delta that made Spike 002 the breakthrough.

### 7.2 Association and grounding A/Bs

| lever | result | verdict |
|---|---|---|
| dedicated association channel | mhe 0 → 74.3 (224q) | **graduated** |
| causal-family chain picker (168 mined chains) | mhe 52.9 → 87.0 (anchor) | graduated (feeds tfix 54-q slice at 88.9) |
| type prior | sh@10 33.9 → 42.4 | graduated |
| task-targeted priming, workstation | success 0.071 → 0.214 (14 tasks, 2W/0L) | niche = grounding, shipped |
| **George edge grounding over bridge** | cortex-fact 0.0 → 0.25, capability neutral, 0 losses (12 probes) | graduated to briefing path |
| anchoring fix (vector anchors + answer-aware snippets) | 0.2 → 0.45, coverage 0.2 → 0.4, items 1.3 → 3.7 | graduated (biggest priming lever was anchoring, not the gate) |
| Hebbian edge plasticity | sh@10 +0.0, mhe −2.8 | **falsified** (kept default-off) |
| model-native embeddings | recall@10 0.051 vs 0.288 | **falsified** |
| D4 pool diversification | 0 wins / 1 loss, gold_in_pool 6/10 | **falsified** — ranking was never the failure |
| contradiction-trap (Skill Imitation) | trap arm all 0.0 | mechanism live, known-answer probes required before scoring |

### 7.3 The config-drift result (published negative)
Spike 003's premise was that a stronger embedder would lift end-to-end recall beyond the lexical floor. Gate1 validated the vector-layer fix (exact-fact gold visibility 0/18 → 12/18, guardrail +0.041 forgetting). Gate2 paired the arms on the live 236q exam: **pilot == prod == 94.5**. The vector win is real at the vector layer and *invisible* end-to-end because BM25 already recalls exact-fact golds in the hybrid. We reported our own "+1.0 improvement" as config drift the same week we found it [11]. The generalizable finding: in hybrid stacks with a healthy lexical channel, embedding-precision wins on exact-fact golds are masked, and **writer/lifecycle quality, not embedder quality, is the remaining precision lever** — which is precisely W1's thesis, arrived at independently from the opposite side.

### 7.4 Governance receipts
The autopilot's tier-1 guard flagged a dead supply stream (run 92) and kept flagging until the governance record closed (run 101): the disable was *deliberate*, steno telemetry having failed the "is this signal?" audit [2]. The system's memory now includes the decision to forget, with provenance.

## 8. W0: the answerability flywheel (live as of today)

The question W1 answers is *can a trained writer beat prompted extraction?* The question we answered today is *can we make every ordinary write produce its own training supervision, with no extra work?* Three legs, per engram, on the nightly cycle:

1. **Auto-question** — one evidence-anchored NL question generated from the record (MemoraX §5.2.1 construction, single-question form).
2. **Leak probe** — §6.3 pipeline on the live engram: if prior knowledge alone recovers it, the engram is generic knowledge that should not have occupied cortex space (`generic`).
3. **Recovery probe** — the *production* engine must surface the engram within top-10 for its own question (via the same stdio MCP path the harness uses); miss = `unfindable`, an otherwise invisible retrieval failure caught at write time, not exam time.

Classification: `good / generic / unfindable / error`, resumable cache (`data/edu/answerability_cache.jsonl`), fail-silent queue on the server write path (`create_memory` → `answerability_queue.jsonl`) — telemetry may never break a memory. **The loop is closed in production**: after the server restart, an ordinary write returned `answerability_queued: true`, the nightly drain classified it `good` at rank 1, and all four day-one rows read `good` — zero manual steps anywhere in write → queue → probe → verdict. The cache is by construction the reward substrate for LoRA-SFT (W1) and two-stage GRPO (W2) on our hardware (the same torch/TRL/PEFT stack that produced the embedder fine-tune; 2×RTX 3090 fits a 4B–8B LoRA writer; W1's 0.8B result [8, §5.5] suggests an on-George writer is viable).

### 8.4 Public distribution
The flywheel ships open-source in `engram-cortex` [12], the packaged form of this server (MIT; queue on `create_memory` with `ENGRAM_ANSWERABILITY=0` opt-out; `engram-answerability` CLI running all three legs against the user's own endpoints and engine; docs/ANSWERABILITY.md). The release doubles as a second-order case study in verification discipline: the hosting platform's auto-release (a) built one tagged version from a stale pinned commit and (b) re-fired on a release *edit*, producing a phantom slot; final alignment at 0.3.2 across PyPI, the official MCP registry, and Glama was established by readback — a pip-installed wheel, a registry query, and build-log `checkout <sha>` lines — never by trusting the automation's success message.

## 9. Limitations

- **Single operator, internal benchmarks.** 236 questions over one corpus; no public-benchmark coverage; no external replication of any number here. Our claim is methodology + longitudinal evidence, not leaderboard position.
- **LLM-judged, no human eval.** The empty-memory judge is one frozen model, temp 0; adversarially probed (§6.3) but unreplicated across judges.
- **MRR understates delivered depth** (pool-cap physics, ~20 results returned; scores are cutoff-scoped). Full pool-50 dumps remain on disk; we report both where relevant.
- **Tier/foresight coverage is backfill-skewed** (§4 caveat); the trustworthy subset is smaller than "99.8% coverage" suggests.
- **Corpus-scale asymmetry**: our May-2026 migration cohort makes raw totals incomparable to systems counting only experience; we report both (30,151 total, ~15k experience).
- **W0 is today-old.** Aggregate leak/unfindable rates mean nothing at n=2; §4 presents them as mechanism proof only.
- **No trained writer yet.** We deliberately describe the substrate before claiming the result.

## 10. Future work

W1: LoRA writer (4B–8B) SFT on ≥1–2k flywheel verdicts; W2: two-stage GRPO with the §6-certified harness as frozen reward, publishing Quality/Efficient operating points like W1's compression dial. Lifecycle training: teach the writer to *emit supersede/link intent* (the add-only gap W1 leaves open). Consolidation: curriculum-governed community distillation with tier-promotion as its review gate. Curiosity program Phase B (operator-gated): exploration as a supply axis. External validation: release the eval harness + filter tooling so at least the methodology is replicable by others.

## 11. Reproducibility

- **Artifacts:** `data/edu/report/base_stats.json` (this report's §3–4 numbers, generated 2026-12-24T15:27Z, read-only bolt queries + parsed eval JSONs); `data/edu/report/timeline.json` (Appendix A, commit-cited); `data/edu/empty_memory_report.json` (per-question filter audit); evalset sha `a6705c3a` (236q) and `evalset_v2_tfix_em.json` (234q certified).
- **Code:** harness `scripts/edu/harness.py`, builder `eval_v2.py`, filters `empty_memory_filter.py` (commit `80b0cbe6`), flywheel `engram_answerability.py` + `src/ucis_kafka/answerability.py` (commit `7e4d0bfb`), tests `tests/edu/test_{empty_memory_filter,engram_answerability}.py`.
- **Environment:** llama.cpp/Qwen4-35B-A3B :8083 (answer/judge, frozen for all reported runs); domain-tuned Qwen3-Embedding-8B :8082; Memgraph 3.15 :7691; frozen-anchor store 7699 (pinned 3.14 container); autopilot STATE.json runs=111.
- **Commands:** every table row cites a result file whose header records its exact command line (evalset sha, mode, cutoff, URI, margin).

## Appendix A — Milestones (condensed; full JSON: `data/edu/report/timeline.json`)

| date | phase | milestone |
|---|---|---|
| 2026-03-06 | self-evolution | nightly self-evolution scheduler deployed (`docs/self_evolution_scheduler_deployment.md`) |
| 2026-03-16 | foundation | shared Memory Domain becomes agent substrate (7cc2be5a) |
| 2026-05 | foundation | bulk migration cohort (15,677 records) — later source of placeholder-date hazard |
| 2026-11-23 | foundation | memory-server decomposition PR #345 (2526bfe3…) |
| 2026-12-04 | education | Memory Education Program PRP opens (audit: 170:1 sim:causal) |
| 2026-12-05 | education | Phases 0–2: eval harness v1, hygiene, 152+413 causal edges applied |
| 2026-12-06 | education | Phase 3 consolidation: 124 Wisdom + 1,103 provenance; program closes, G-Delta honest-miss |
| 2026-12-06 | association | Cortex Association PRP drafted; autopilot seeded (run counter born) |
| 2026-12-07 | association | evalset v2 frozen: 224q, unreachability filter, margin abstention (a3819548) |
| 2026-12-09 | association | **association channel: mhe 0→74.3, overall 34.8→68.3** (4a2816a6); G-Hops closes as pre-registered null |
| 2026-12-10 | association | G-Learning/G-Shelf/G-Migrate pass; first consolidation invalidates 182 nodes |
| 2026-12-10 | edge | George wired to cortex via bridge; Nanbeige4.3-3B on 8GB (245d4813) |
| 2026-12-13 | association | G-Stream day-7 gate PASS (2,512 steno nodes, zero collisions) |
| 2026-12-14 | association | type prior graduated (sh@10 33.9→42.4); depth rebaseline 85.7 |
| 2026-12-16 | foundation | foundation PRP closes: retrieval-only after 3 failed fine-tune attempts; awareness proxy :8085 ships |
| 2026-12-19 | measurement | spikes 001 falsified (native embeddings); **spike 002 8B: sh 37.3→71.2** (714ddafe) |
| 2026-12-20 | measurement | tuned embedder shipped :8082 (ac021cc6); temporal direction fix + **236q tfix evalset frozen** (23396f7b); reachability/crowd-out repairs; mhe redesign reverted then causal-picker lift 52.9→87.0 |
| 2026-12-21 | lifecycle | steno supply disable confirmed deliberate (run 92 flag); purge validated on live prod 93.8 (304c2e29) |
| 2026-12-22 | lifecycle | usage-rate lifecycle P0–P2 (probation discipline); epistemic tiers ship; 234q clean variant |
| 2026-12-22 | edge | George read/write engrams + daily dev-engram timer (a7029930) |
| 2026-12-23 | measurement | spike 003 gate2 paired: **pilot==prod==94.5, "+1" was config drift** (ffccb24a) |
| 2026-12-24 | measurement | empty-memory filter certifies evalset 98.8% (80b0cbe6); **W0 flywheel live** (7e4d0bfb); curiosity census: 2.87 connections/fire, revision due; report v0.2 + **flywheel open-sourced: engram-cortex 0.3.2** on PyPI / MCP registry / Glama (package commits f3c5a4d, 464151c; auto-release stale-pin + edit-trigger incidents documented §8.4) |

## Appendix B — Label & type census
See `data/edu/report/base_stats.json` (verbatim machine-readable census: 44 labels, 31 memory_types, 39 edge types, monthly cohorts, community sizes). Generated by read-only queries 2026-12-24T15:27Z; regenerable via the same script path recorded in the file.

---
### References
[1] PRPs/memory_education_program_prp.md (closed 2026-12-06, findings incl. G-Delta miss).
[2] commits e76ec62b, 285385a2, c7b6d19b; data/edu/cortex_autopilot/STATE.json.
[3] commit 4a2816a6; engine `UCIS_ASSOCIATION_CHANNEL` (+ unit tests, tests/edu).
[4] commits a7d77a84, c80fa079; PRPs/epistemic_tier_tagging_scope.md (backfill over-match lesson).
[5] commits b29bf974, a3819548; data/edu/evalset_v2.json metadata.
[6] commits d2516cce, 2c61c82d.
[7] spikes/002-domain-tuned-embedder/eval8b_{finetuned,generic}.json; commit 714ddafe.
[8] MemoraX Team, "Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents," arXiv:2612.37536v1, Dec 2026.
[9] spikes/002-domain-tuned-embedder/eval_lifecycle_after.json.
[10] commit 304c2e29 (eval_003c_prod_live_938.json).
[11] commits 346e66d2, ffccb24a; spikes/003-embedder-precision/eval_003c_8b_{pilot,prodarm}.json.
[12] engram-cortex: https://pypi.org/project/engram-cortex/ (0.3.2) · https://github.com/jmm2020/engram-cortex (main 464151c; docs/ANSWERABILITY.md) · official MCP registry `io.github.jmm2020/engram-cortex` · https://glama.ai/mcp/servers/jmm2020/engram-cortex.
