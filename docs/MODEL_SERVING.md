# Serving multiple local models behind one stable endpoint

A memory cortex needs a served LLM, and you will swap models over time. This guide
captures the patterns that keep clients stable across swaps and the pitfalls that
silently break them. It is engine-agnostic but examples use llama.cpp `llama-server`.

## One canonical port, one model at a time

Large models are mutually exclusive on the same GPUs. Run every chat-model container
publishing the **same host port** (container listens on its own internal port); only
one is loaded at a time, so there are no port conflicts and clients need zero
reconfiguration to switch brains.

```
docker run -d --name model-a --gpus all --restart unless-stopped \
  -p 8083:8080 -v /models/a:/models:ro <image> -m /models/a/model.gguf ...
# swap: docker stop model-a && docker start model-b   (both publish :8083)
```

- Use a **generic client model name** (e.g. `local-model`). A single-model server
  ignores the request `model` field and serves whatever is loaded, so per-model client
  names only drift onto scattered ports. Re-qualify the *model* on swap, not the name.
- Lock competing containers out of auto-start (`docker update --restart=no ...`) so a
  reboot lands in the default mode. Primary `unless-stopped`, alternates `no`.
- Keep a committed **recreate script** per model so the chosen config survives the next
  recreation instead of living in shell history.

## Chat-template kwargs are a per-model CONTRACT, not a universal API

Reasoning control differs by model family, and a swap changes the contract. Audit
**every** LLM caller, not just the one that broke:

| Family | Reasoning kwarg | Accepted values | Notes |
|---|---|---|---|
| Qwen-style | `enable_thinking` + `reasoning_effort` | xhigh, high, low, **off** | template **validates consistency**: `enable_thinking=false` with `reasoning_effort=high` raises "Conflicting thinking settings"; **no `medium`** |
| Muse-Glimmer-style | `reasoning_effort` | low, **medium**, high, xhigh | **ignores** `enable_thinking` |
| forced-off | server `--reasoning off` | off | reasoning disabled server-side |

Consequences:
- A caller tuned for one family can **error** on another. Passing both kwarg families
  is not always safe: a validating template rejects conflicting/unknown values.
- The lowest-common-denominator safe pair is `enable_thinking=false` +
  `reasoning_effort=off` (valid on both validating and ignoring templates), at the cost
  of disabling reasoning. Otherwise **detect the loaded model** (`GET /props` /
  `/v1/models`) and send the matching profile.
- Reasoning models spend `max_tokens` on `reasoning_content`. A short budget returns
  HTTP 200 with **empty `content`** (`finish_reason: length`) — a silent failure, not an
  error. Raise any `max_tokens` < ~1000 for reasoning models, or read
  `reasoning_content`.

## Context sizing: VRAM is not just KV

Raising context costs **two** growing buffers: the KV cache (linear in tokens) AND the
compute/pp buffer (scales with `n_ctx_slot * n_ubatch`). Halve `-ub` to offset doubling
context. `--parallel N` splits `-c` into N slots; for a full-window single conversation
use `--parallel 1 -c <window>`.

- **Sliding-window / hybrid attention** models bound KV: only the global/full-attention
  layers hold per-token KV, so context is cheap and large bumps fit easily. Read the
  HF `config.json` (`full_attention_interval`, `layer_types`, `num_key_value_heads`,
  `head_dim`) and compute the fit; bump empirically while the *tighter* card keeps
  headroom.
- Keep >= 1 GiB VRAM headroom after load — a passing smoke test does not prove runtime
  fit; compute buffers under real traffic can OOM a config that loaded clean.
- **Sync every client's declared context window** to the loaded model's real `-c`
  (read `GET /props` -> `default_generation_settings.n_ctx`, the authoritative value,
  not a hardcoded `-c` or the model's native ceiling). A client declaring the big
  model's window sends over-long history to a small model and 400s on the first turn
  after a swap. Put the sync in the swap script itself, both directions.

## Mode swaps without breaking the launching agent

If the agent orchestrating the swap runs on the same endpoint, give the swap a grace
delay before stopping it, run detached under a watchdog, and use an EXIT/TERM trap that
**always restores the primary model**. Verify the round-trip ends in the default mode
and re-sync clients.

## Measure upgrades, don't trust vendor benchmarks

Run a fixed, auto-scored quality battery on the outgoing model, swap on the same port,
run the *identical* battery on the incoming one, and diff per-category pass counts plus
throughput. Score coding by **execution** (extract code, run assertions), tool-use by
**parsing emitted `tool_calls` JSON**, math by the extracted final number. Fix the
thinking mode to the deployment setting for both models — an A/B that lets one think
and the other not measures the *mode*, not the *model*. The differentiator between two
strong models is often tool-use, not reasoning. A basic battery may be at ceiling for
all candidates; then the real differences are latency, context, and architecture
(dense vs MoE active-params), so choose by role.