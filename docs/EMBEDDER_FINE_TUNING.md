# Domain-tuning the embedder for precise recall

Hybrid recall (BM25 + vector) gets the right memory *into the candidate pool*, but a generic
embedder often ranks near-duplicate noise above the one correct engram. **Domain-tuning the
embedder** on `(query, gold, hard-negative)` triples teaches it to discriminate. In our case
study this lifted **single-hop recall@10 from ~37 to ~73** on a held-out eval, with no regression
on traversal/chain recall — the single biggest precision gain we found after five reranker/scorer
signals, Hebbian edge plasticity, and model-native embeddings all failed.

This page is the recipe and the pitfalls. The scripts are generic (`examples/fine_tune_embedder.py`,
`examples/embed_server.py`); bring your own triples.

---

## 1. Why fine-tune the embedder, not add a reranker

Rerankers reorder a *fixed* candidate pool. If the gold is already in the pool but ranked low
because the embedding space doesn't separate it from noise, a reranker trained on generic
relevance often can't fix it (we measured five such signals null/negative). Changing the
**representation itself** — so the vector space surfaces and ranks the gold correctly — is a
different, more powerful lever.

## 2. Training data: hard negatives are the whole game

- Positives: `(query, the correct passage)`.
- Negatives: the passages that **actually outrank the gold** in your current retrieval —
  same-topic session logs, document chunks, sibling memories. Random negatives teach nothing.
- Keep train/test **leakage-free** (disjoint gold sets). We trained on one eval split and
  validated on a held-out split.

Format (`triples.jsonl`):

```json
{"query": "...", "positive": "correct passage", "negative": "hard negative passage"}
```

## 3. LoRA recipe

```bash
python examples/fine_tune_embedder.py \
    --base Qwen/Qwen3-Embedding-0.6B \
    --triples triples.jsonl --out ft-model \
    --epochs 4 --rank 16 --batch-size 2
```

- LoRA `r=16, alpha=32` on `q/k/v/o/gate/up/down`, `MultipleNegativesRankingLoss`, ~4 epochs.
- `max_seq_length=256`, gradient checkpointing, bf16 — keeps an 8B model within one 24 GB GPU.
- A few hundred well-chosen triples are enough; this is discrimination, not knowledge injection.

## 4. CRITICAL: serve the adapter DYNAMICALLY — do not bake it into GGUF

The fine-tuning weight delta is **tiny** (mean ~0.04% of weight magnitude). That is *below the
rounding step of bf16, f16, Q8 and Q4 alike*. Merging the adapter into the base and exporting a
quantized GGUF **rounds the delta away** — we measured the gain vanish at every quantization
(Q4_K_M, Q8_0, even f16).

The gain only survives when the adapter is applied **at runtime**: `base(x) + lora(x)` with
full-precision accumulation. So serve the base + adapter with sentence-transformers
(`examples/embed_server.py`), not a baked GGUF.

```bash
python examples/embed_server.py --model ft-model --port 8082 --device cpu --threads 16
```

The server includes a **startup warm-up probe** so the first real request isn't a cold forward
pass that overruns a client timeout.

## 5. Match the base model's pooling and prompt

- **Pooling:** Qwen3-Embedding uses **last-token** pooling, not mean. Serving it with mean
  pooling silently destroys quality. The server follows the model's own pooling config.
- **Query prompt:** Qwen3-Embedding expects queries prefixed with its instruction prompt
  (`Instruct: …\nQuery: …`); passages are embedded raw. Apply the prompt to *queries* in your
  search code, not to documents.

## 6. Validate through the real pipeline, on held-out data

Offline gains on a fixed candidate pool do **not** guarantee pipeline gains (a reranker we
tested scored 67.8% offline but 16.9% in the pipeline). Re-embed your corpus with the tuned
model and run your actual retrieval + grading on a held-out split. Check that chain/traversal
recall does not regress (a barrier invariant that protects traversal-reached items helps).

## 7. Re-embed the corpus

After tuning, re-embed all engrams with the new model (passages raw, no query prompt) and rebuild
the vector index at the model's dimension. Keep a backup of the original embeddings for rollback.

---

### Summary of pitfalls (each cost us a measured dead end)

| Pitfall | Symptom | Fix |
|---|---|---|
| Baking LoRA into GGUF | gain vanishes at Q4/Q8/f16 | serve adapter dynamically |
| Mean pooling on a last-token model | embeddings near-random | follow model pooling config |
| Missing query prompt | tuned model underperforms | prefix queries with the instruction |
| Random negatives | no discrimination learned | use the noise that outranks gold |
| Offline-only validation | gain doesn't transfer | validate through the real pipeline |
| Cold first request | timeout → BM25 fallback | startup warm-up probe |