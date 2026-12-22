"""Domain-tune a sentence-transformers embedder with LoRA on (query, positive, negative) triples.

Why: a generic embedder retrieves *similar* text but does not discriminate the one correct
memory from near-duplicate noise. Fine-tuning on (query, gold, hard-negative) triples teaches
that discrimination. In our case study this lifted single-hop recall@10 from ~37 to ~73.

Triples JSONL format (one object per line):
    {"query": "...", "positive": "the correct passage", "negative": "a hard negative passage"}

Hard negatives matter: use the passages that actually outrank the gold in your retrieval
(e.g. same-topic session logs / document chunks), not random text.

Usage:
    python fine_tune_embedder.py --base Qwen/Qwen3-Embedding-0.6B \
        --triples triples.jsonl --out ft-model --epochs 4 --rank 16

IMPORTANT: this saves a LoRA ADAPTER (base referenced by name). Serve it DYNAMICALLY
(see embed_server.py) — do NOT bake/merge it into GGUF for serving. The fine-tuning delta
is tiny and quantization/baking rounds it away (see docs/EMBEDDER_FINE_TUNING.md).
"""
import argparse
import json
import torch
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from peft import LoraConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="HF base embedder, e.g. Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--triples", required=True, help="JSONL of {query, positive, negative}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    triples = [json.loads(ln) for ln in open(args.triples) if ln.strip()]
    examples = [InputExample(texts=[t["query"], t["positive"], t["negative"]]) for t in triples]
    print(f"triples: {len(examples)}", flush=True)

    model = SentenceTransformer(args.base, device=args.device, model_kwargs={"dtype": torch.bfloat16})
    model.max_seq_length = args.max_seq
    model.gradient_checkpointing_enable()
    lora = LoraConfig(
        r=args.rank, lora_alpha=args.rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="FEATURE_EXTRACTION",
    )
    model.add_adapter(lora)
    print("trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)

    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(train_objectives=[(loader, loss)], epochs=args.epochs, warmup_steps=20,
              show_progress_bar=True, output_path=args.out, use_amp=False)
    model.save(args.out)
    print("saved adapter to", args.out, flush=True)


if __name__ == "__main__":
    main()