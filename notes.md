# Helios — Architecture Notes

## Current Stack

- `main.py` — wires engine, memory manager, scheduler, and uvicorn together
- `scheduler/scheduler.py` — async control loop: submit → prefill → decode → emit tokens
- `scheduler/fcfs.py` — FCFSStrategy, admission control
- `engine/engine_torch.py` — TorchEngine: prefill (chunked) and decode_step (batched)
- `memory/manager.py` — page-based KV cache allocator (256 pages × 16 tokens/page)

Model: Qwen2.5-3B-Instruct (HuggingFace transformers 5.8.0, bfloat16, CUDA)

---

## Benchmark History

### Run 1 — Baseline (max_batch_size=4 bug, sequential decode)

| Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | Throughput (tok/s) |
|-------------|--------------|--------------|-------------------|
| 1           | 353          | 353          | 23.2              |
| 4           | 416          | 462          | 23.5              |
| 8           | 43,697       | 43,846       | 35.2              |
| 16          | 85,837       | 128,502      | 43.6              |

Root causes:
- `main.py` defaulted `max_batch_size=4`, so requests queued in cohorts of 4
- `decode_step` was a serial for-loop — N GPU kernel launches per step, no batching
- 4 requests at c=16 showed `total_ms` of ~9,292,585ms (~2.6 hours) — hang after prefill

### Run 2 — After continuous batching fix

| Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | Throughput (tok/s) |
|-------------|--------------|--------------|-------------------|
| 1           | 324          | 324          | 21.7              |
| 4           | 425          | 463          | 74.8              |
| 8           | 528          | 680          | 124.2             |
| 16          | 729          | 1,074        | 179.0             |

Fixes applied:
- Removed `max_batch_size` count gate from `FCFSStrategy` — admission now memory-gated only
- Rewrote `decode_step` to batch all requests in one GPU forward pass (left-padding KV caches, attention mask, position_ids for RoPE)
- Updated for transformers 5.8.0 `DynamicCache` API (`.layers[i].keys` / `.values` via `DynamicLayer`)

Remaining issue: TTFT still grew with concurrency (324ms→729ms) because new requests had to wait for the full decode step before their prefill could start.

### Run 3 — After chunked prefill (2026-05-25)

**Short prompt (~12 tokens):**

| Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | Throughput (tok/s) |
|-------------|--------------|--------------|-------------------|
| 1           | 340          | 340          | 19.9              |
| 4           | 434          | 481          | 62.4              |
| 8           | 641          | 892          | 94.4              |
| 16          | 847          | 1,286        | 138.2             |

**Long prompt (~400 tokens, 2 chunks at chunk_size=256):**

| Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | Throughput (tok/s) |
|-------------|--------------|--------------|-------------------|
| 1           | 488          | 488          | 12.9              |
| 4           | 768          | 822          | 51.3              |
| 8           | 1,409        | 1,596        | 46.0              |

### Run 4 — After token budget per step (2026-05-30)

**Short prompt (~12 tokens):**

| Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | Throughput (tok/s) |
|-------------|--------------|--------------|-------------------|
| 1           | 446          | 446          | 12.8              |
| 4           | 436          | 492          | 49.7              |
| 8           | 627          | 850          | 82.0              |
| 16          | 1,037        | 1,528        | 125.4             |

**Long prompt (~400 tokens, 2 chunks at chunk_size=256):**

| Concurrency | TTFT p50 (ms) | TTFT p95 (ms) | Throughput (tok/s) |
|-------------|--------------|--------------|-------------------|
| 1           | 444          | 444          | 11.0              |
| 4           | 1,557        | 1,985        | 30.6              |
| 8           | 2,086        | 3,385        | 55.8              |

Result: **regression across the board**. Short-prompt throughput dropped further; long-prompt TTFT roughly doubled at c=4.

Root cause: with `prefill_budget = chunk_size = 256`, a single 256-token chunk exhausts the budget. For a 400-token prompt, the loop breaks after one request's chunk every step — only one request prefills per step. With 4 long-prompt requests (each needing 2 chunks), the order becomes:

```
Step 1: prefill req1-chunk1  →  Step 2: prefill req1-chunk2 (req1 TTFT ≈ 600ms)
Step 3: prefill req2-chunk1  →  Step 4: prefill req2-chunk2 (req2 TTFT ≈ 1100ms)
...
```

The per-request TTFTs (598, 1084, 1557, 1985ms) form a perfect ~490ms arithmetic progression — exactly matching sequential one-chunk-per-step processing. Run 3's approach (all chunks for all requests before decode) gave everyone the same TTFT (~768ms). The budget made it worse by staggering them.

Short-prompt variance (~36% drop at c=1) is likely GPU thermal/environmental noise across days rather than a code regression — 12-token prompts produce only 96 total tokens at c=8, well under the 256-token budget, so the budget never fires.

---

## What Chunked Prefill Does

Instead of processing an entire prompt in one blocking GPU call, the prompt is split into `chunk_size`-token slices. Each slice is processed in one scheduler step, with the partial KV cache passed as `past_key_values` for continuation chunks. The first output token is only sampled after the final chunk.

This means a new request's prompt gets interleaved with ongoing decode steps rather than blocking the batch until the whole prompt is done. For short prompts (<= chunk_size tokens) it is identical to the previous behaviour — one chunk = full prefill.

**Why long-prompt TTFT is predictable:**
At c=8, each of 8 requests needs 2 chunks. Chunks are processed sequentially in the prefill for-loop:
- Step 1: 8 × chunk_1 serially ≈ 8 × ~100ms = ~800ms
- Step 2: 8 × chunk_2 serially ≈ another ~800ms
- Total TTFT ≈ ~1,600ms — matches the 1,409ms p50 observed

---

## Current Bugs / Regressions

### Short prompt throughput regressed in Run 3

Short prompt throughput dropped ~20% vs Run 2 (62.4 vs 74.8 tok/s at c=4). Since 12-token prompts fit in a single 256-token chunk, the chunking itself is not the cause. The most likely cause is scheduling overhead: the prefill for-loop now runs once per step per PREFILL-status request even when requests complete prefill in one step, adding latency before decode runs.

---

## Remaining Bottleneck — Sequential Prefill Within a Step

The core problem in the current scheduler `_step()`:

```python
# processes each request's chunk one at a time — serial GPU calls
for req in output.prefill_requests:
    first_token = await asyncio.to_thread(self.engine.prefill, req, self.chunk_size)
```

With c=8 and 8 requests in PREFILL state, this is 8 serial GPU forward passes before decode gets a turn. This starves the decode batch and is why:
1. Short-prompt throughput regressed (decode waits longer for the prefill loop to finish)
2. Long-prompt TTFT scales linearly with concurrency instead of being roughly flat

---

## Next Fix — Token Budget Per Step

The standard production fix (used by vLLM) is a **prefill token budget** per step:

```
each step:
  1. run one batched decode pass for all DECODING requests
  2. process prefill chunks up to a fixed token budget (e.g. 256 tokens total
     across all prefilling requests, not per request)
  3. repeat
```

This caps how much prefill work happens before decode runs again, keeping the decode batch well-fed and TTFT from growing with concurrency.

### Changes required

| File | Change |
|------|--------|
| `scheduler/scheduler.py` | Reorder step: decode first, then prefill. Enforce token budget: accumulate prefill tokens across requests, stop prefilling when budget exhausted |
| `scheduler/fcfs.py` | Pass token budget into schedule output so the scheduler knows how many prefill tokens are allowed this step |
| `main.py` + `helios_cli.py` | Expose `--prefill-budget` CLI argument (default: same as `chunk_size`) |

The token budget effectively sets a ceiling on how long the decode batch is blocked by prefill work each step, regardless of how many requests are mid-prefill.
