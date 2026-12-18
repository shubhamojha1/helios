# Helios (Rust) — Roadmap

Started 2026-12-17. Full rewrite from scratch. Old Python version: git tag `python-v0`.

## Claim we are building toward

Lowest-overhead LLM server on **one consumer GPU, Windows-native**, benchmarked
against vLLM (in WSL2) on the same machine: RTX 4070 Laptop, 8 GB, CUDA 12.6.
Model: Qwen2.5-0.5B-Instruct for development, up to 3B for the published table. fp16/bf16.

## Decided

| Layer | Choice |
|---|---|
| GPU access | `cudarc` (driver + NVRTC bindings only). Every kernel and the allocator are ours. |
| Matrix multiply | Our own kernel first (naive, then tiled). Swap to cuBLAS before publishing, because vLLM uses it too. |
| Weights | Our own safetensors loader. |
| Tokenizer | Our own byte-level BPE, checked token-for-token against HF. |
| Correctness oracle | Python + HF `transformers`, test-only, in `tools/`. Never in the server. |
| Benchmark client | Existing `benchmarks/throughput.py` (talks HTTP, so the same script hits Helios and vLLM). |
| Working mode | `pair` plugin: user writes critical code, Claude asks/sketches/reviews. |

## Open questions (decide at the start of the unit that needs them)

- M0: `serde_json` for the safetensors header and config.json, or hand-written JSON parser?
- M2: `regex` crate for Qwen's pre-tokenizer split pattern, or hand-written splitter?
- M2: chat template: hard-code Qwen's ChatML format, or a template engine?
- M7: `axum` + `tokio` for HTTP/SSE?

## Milestones

Each ends on a check that can fail. No milestone starts before the previous check passes.

### M0 — Setup
- `cargo init --name helios`, add `cudarc`.
- Download `Qwen/Qwen2.5-0.5B-Instruct` (safetensors, ~1 GB).
- `tools/oracle.py`: given a prompt, dump HF token ids, logits of step 0, and 32 greedy tokens to JSON.
- **Check:** `cargo run` prints hello; oracle JSON exists.

### M1 — Weights (safetensors loader)
- File = `[u64 LE header len N][N bytes JSON][raw bytes]`; offsets relative to end of header.
- Validate untrusted input: header fits file, `end - start == product(shape) * dtype_size`, ranges inside data.
- **Check:** 290 tensors (24 layers × 12 + embed + final norm; lm_head is tied to embed);
  `model.embed_tokens.weight` is BF16 `[151936, 896]`.

### M2 — Tokenizer
- Byte-level BPE from `vocab.json` + `merges.txt`, pre-tokenizer split, special tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`).
- Chat template for ChatML.
- **Check:** ids identical to HF on a fixed corpus (ASCII, unicode, code, emoji, whitespace runs); decode(encode(x)) == x.

### M3 — CPU reference forward pass (f32, slow, correct)
- Embedding, 24 × [RMSNorm, Q/K/V (with bias), RoPE (theta 1e6), grouped-query attention
  (14 query heads, 2 KV heads, head_dim 64), O proj, RMSNorm, SwiGLU MLP (4864)], final norm, tied lm_head.
  Verify all numbers against `config.json` before use.
- Simple contiguous KV cache, one request.
- **Check:** step-0 logits within tolerance of HF; 32 greedy tokens identical.
  This becomes the in-Rust oracle for every GPU kernel.

### M4 — GPU primitives
- Device + stream, NVRTC compile, buffer alloc/upload/download.
- Kernels: RMSNorm, RoPE, SiLU×mul, residual add, softmax, embedding gather, argmax.
- GEMM: naive → tiled (shared memory). Measure GFLOP/s vs theoretical peak.
- **Check:** each kernel matches the CPU reference on random inputs.

### M5 — GPU forward, single request
- Whole model on GPU, contiguous KV cache, greedy decode.
- **Check:** greedy tokens match M3; record batch-1 tok/s vs HF and vLLM.

### M6 — Paged KV cache + batched decode
- Fixed-size KV blocks in one GPU pool, per-request block table, paged-attention decode kernel.
- **Check:** N concurrent requests produce exactly the tokens each produces alone; blocks all freed after.

### M7 — Server + scheduler
- OpenAI `/v1/chat/completions`, streaming (SSE) and non-streaming, cancellation, EOS, `max_tokens`.
- Continuous batching: decode first, chunked prefill under a token budget, admission gated by free KV blocks.
- **Check:** scheduler tests with a fake engine (no GPU); cancel mid-stream frees blocks; no stuck requests.

### M8 — Benchmark and publish
- Fix `throughput.py` metrics: count tokenizer tokens, wall-clock throughput, p50/p95 TTFT and latency, failures, peak VRAM, env metadata.
- vLLM in WSL2, same model/dtype/workloads (short, long, mixed prompts; concurrency 1/4/8/16).
- Swap in cuBLAS; then CUDA graphs and fused kernels, one at a time, each measured.
- **Check:** reproducible table + raw JSON committed; README states limits honestly.

## Deferred (not before M8)

Quantization / GGUF, prefix caching, preemption, multi-GPU, speculative decoding, other model families.
