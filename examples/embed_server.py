"""Serve a sentence-transformers embedder (base + optional LoRA adapter) over /v1/embeddings.

DYNAMIC adapter application is the point: the model computes base(x) + lora(x) at runtime with
full-precision accumulation, which preserves fine-tuning gains that baking the adapter into
quantized GGUF weights destroys. A startup warm-up probe avoids a cold first request.

Usage:
    python embed_server.py --model ft-model --port 8082 --device cpu --threads 16
    # ft-model is the adapter dir from fine_tune_embedder.py (base loaded by name),
    # or any plain sentence-transformers model dir / HF name.

Endpoints: POST /v1/embeddings {"input": str | [str]}, GET /health, GET /v1/models.
Pooling follows the model's own config (e.g. Qwen3-Embedding uses last-token, NOT mean).
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import torch
from sentence_transformers import SentenceTransformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-seq", type=int, default=512)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    print(f"loading {args.model} ({args.device})...", flush=True)
    model = SentenceTransformer(args.model, device=args.device, model_kwargs={"dtype": torch.float32})
    model.max_seq_length = args.max_seq
    print("warming up...", flush=True)
    model.encode(["warmup probe"], normalize_embeddings=True, batch_size=1, show_progress_bar=False)
    print("ready", flush=True)

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/embeddings":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n))
            inp = body.get("input", "")
            texts = inp if isinstance(inp, list) else [inp]
            emb = model.encode(texts, normalize_embeddings=True, batch_size=8, show_progress_bar=False)
            resp = json.dumps({"data": [{"embedding": e.tolist(), "index": i} for i, e in enumerate(emb)],
                               "model": body.get("model", "local")}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            elif self.path == "/v1/models":
                resp = json.dumps({"data": [{"id": "local-embedding"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            else:
                self.send_error(404)

        def log_message(self, *a):
            pass

    print(f"serving on :{args.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", args.port), H).serve_forever()


if __name__ == "__main__":
    main()