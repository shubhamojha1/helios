# Helios Next Steps

## End Goal

Helios will be a reproducible, single-GPU LLM serving prototype that demonstrates
how continuous batching and chunked prefill affect throughput and time-to-first-token.
It will expose a small OpenAI-compatible streaming API and provide benchmarks that
compare different scheduling strategies.

Helios v0.1 is an inference-systems project and experimental serving runtime. It is
not intended to compete with production servers such as vLLM.

## Definition of Done

Helios v0.1 is complete when:

- One PyTorch/Hugging Face backend works from the documented CLI command.
- The `--model` option selects the model that is actually loaded.
- Multiple concurrent requests generate independent, correct outputs.
- Streaming, non-streaming, cancellation, EOS, and token limits work correctly.
- Sequential, continuous-batching, and chunked-prefill scheduling modes can be
  benchmarked under the same conditions.
- Benchmarks cover short, long, and mixed prompts at multiple concurrency levels.
- Results include throughput, TTFT p50/p95, end-to-end latency p50/p95, failures,
  and peak GPU memory.
- Scheduler and API behavior have CPU-only automated tests.
- A GPU smoke test verifies real model inference.
- The test suite runs in CI.
- The README accurately describes the implementation, setup, limitations, and
  benchmark environment.

## Scope for v0.1

### Keep

- PyTorch/Hugging Face model backend
- Per-request KV caches
- Batched decoding
- Continuous batching
- Fair chunked prefill
- OpenAI-compatible chat completion route
- Streaming responses
- Cancellation
- Reproducible benchmark runner and stored results

### Defer

- Custom Q4_K_M CUDA kernels
- Direct GGUF tensor loading
- Multiple inference backends
- Prefix caching
- Request preemption
- Priority scheduling
- A terminal dashboard
- Distributed or multi-GPU serving
- Production-readiness claims

The existing page manager may remain as an explicitly documented simulation, but
it must not be presented as physical GPU KV-cache management unless it is connected
to the model's actual cache allocation.

## Milestone 1: Make the Project Truthful and Runnable

Goal: one documented command starts the backend the code actually uses.

- [ ] Choose PyTorch/Hugging Face as the only v0.1 backend.
- [ ] Make `helios serve --model <path-or-model-id>` load the supplied model.
- [ ] Remove or update GGUF/Mistral-specific defaults and documentation.
- [ ] Use the selected model's chat template instead of constructing a
      Mistral-specific prompt manually.
- [ ] Consolidate duplicate engine configuration definitions.
- [ ] Fix the Python package layout so the complete test suite can be collected.
- [ ] Replace the generated dependency freeze with intentional runtime and
      development dependencies.
- [ ] Verify a clean installation in a fresh virtual environment.

Acceptance checks:

- `helios serve --model <model>` starts successfully.
- `/health` and `/v1/models` reflect the running server and loaded model.
- An OpenAI client can make one streaming and one non-streaming request.
- `pytest --collect-only` completes without errors.

## Milestone 2: Make Concurrent Serving Correct

Goal: scheduling behavior is testable without loading a real model, and concurrent
requests cannot corrupt or block one another unexpectedly.

- [ ] Define a small engine protocol shared by the scheduler and real backend.
- [ ] Build a deterministic fake engine for scheduler tests.
- [ ] Add tests for request admission and state transitions.
- [ ] Add tests for independent concurrent request outputs.
- [ ] Add tests for EOS and `max_tokens` completion.
- [ ] Add tests for waiting, active, completed, and cancelled requests.
- [ ] Ensure inference work does not hold the scheduler lock.
- [ ] Ensure cancellation can be observed between inference steps.
- [ ] Account for prompt tokens plus generation capacity during admission, or
      remove the misleading memory admission gate for v0.1.
- [ ] Return controlled API errors when the scheduler/model is unavailable.
- [ ] Add API tests that run without a GPU.

Acceptance checks:

- CPU-only scheduler and API tests pass.
- Requests with different prompt and output lengths complete independently.
- A request can be cancelled while other requests continue.
- No request remains permanently stuck in waiting or prefill.

## Milestone 3: Establish Reproducible Baselines

Goal: measure scheduling improvements against a stable reference rather than only
comparing runs made on different days or environments.

- [ ] Add an explicit sequential scheduling mode.
- [ ] Preserve a continuous-batched-decode mode without chunked prefill.
- [ ] Record model, dtype, hardware, software versions, seed, warmup, and benchmark
      parameters with every result.
- [ ] Count generated tokenizer tokens rather than streamed text chunks.
- [ ] Measure wall-clock aggregate throughput rather than summing per-request rates.
- [ ] Add p50/p95 end-to-end latency and peak GPU memory.
- [ ] Record failed, cancelled, and timed-out requests.
- [ ] Make benchmark workloads configurable from the CLI.
- [ ] Run short-, long-, and mixed-prompt workloads at concurrency 1, 4, 8, and 16.

Acceptance checks:

- A single command runs the full benchmark matrix and writes machine-readable output.
- Repeating the benchmark under the same conditions produces reasonably stable results.
- The report compares all scheduling modes on the same model and hardware.

## Milestone 4: Implement Fair Chunked Prefill

Goal: prevent long prompts from starving decode work or later prefill requests.

- [ ] Write deterministic tests that reproduce the current head-of-line blocking.
- [ ] Define the scheduling policy before changing the implementation.
- [ ] Rotate fairly among requests with unfinished prefill work.
- [ ] Enforce a total token budget without always restarting from the first request.
- [ ] Decide whether prefill chunks are processed serially or combined into a real
      batch, and document the limitation.
- [ ] Measure scheduling overhead separately from GPU inference time where possible.
- [ ] Tune chunk size and prefill budget using the mixed workload.

Acceptance checks:

- Later requests make bounded progress while a long prompt is being prefetched.
- Existing decoding requests receive regular decode steps.
- Chunked prefill improves fairness without an unexplained correctness regression.
- At concurrency 8, the selected continuous mode targets at least 2x the sequential
  baseline's aggregate throughput.
- Any throughput/latency tradeoff is reported rather than hidden.

## Milestone 5: Package the Result

Goal: another developer can reproduce the demo and understand what was learned.

- [ ] Add CPU-only lint/test CI and an optional documented GPU test workflow.
- [ ] Rewrite the README around the v0.1 goal and actual backend.
- [ ] Include one installation path, one start command, and one client example.
- [ ] Add an architecture diagram that distinguishes implemented and deferred parts.
- [ ] Publish a benchmark table or chart generated from stored raw results.
- [ ] Document known limitations and non-goals.
- [ ] Add a short design note explaining the final scheduling policy.
- [ ] Verify the complete setup from a fresh clone.

Acceptance checks:

- A fresh clone can be installed and exercised by following only the README.
- The documented benchmark command recreates the report format.
- The repository contains no claims that exceed the implementation.

## Immediate Starting Point

Start with Milestone 1 in this order:

1. Fix the package/test collection failure.
2. Make the CLI model argument reach `TorchEngine`.
3. Replace the hand-written Mistral prompt formatter with the tokenizer's chat
   template.
4. Align the README with the PyTorch backend.
5. Add one GPU smoke test and one API test using a fake engine.

Do not optimize the scheduler again until these steps provide a stable, testable
baseline.

## Working Agreement

- Keep each change small enough to test and explain independently.
- Store raw benchmark results; do not rely only on manually copied tables.
- Compare scheduling changes against a fixed baseline on the same environment.
- Treat regressions as findings to investigate, not results to omit.
- Leave changes uncommitted unless a commit is explicitly requested.
