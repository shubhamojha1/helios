# Safetensors loader (M1)
Kind: data-format
Status: agreed
- a safetensors loader acts as a zero-copy file indexer that turns flat binary file on disk into usable framework tensors without parsing or duplicating data in CPU RAM.
- safetensors only hold an index and raw numbers. we read the tensor name, and jump to those bytes and read them.
- Reads JSON header to map tensor name, shape, dtype to exact byte offsets on disk.
- mmap's the file into CPU virtual memory so the OS handles disk reads on demand
- Slices raw pointers at offsets, wraps into zero-copy tensor views

## Goal
- the loader reads model weights from one/more safetensors files(shards), so model running code and GPU upload code can lookup any tensor by name and get its dtype, shape and raw bytes.

## Invariants
- 8 + N <= file size; else error (header too big)
- start <= end <= data section size (file size - 8 - N); else error (out of bounds)
- end - start == product(shape) * dtype size; else error (size mismatch)
- 8 + N and product(shape) * dtype size use checked arithmetic; overflow is an error
- the "__metadata__" key is skipped, not treated as a tensor
- dtype must be BF16, F16, F32; anything else is an error
- a bad file returns Err; the loader never panics on any input
- every tensor listed in index.json exists in the shard it names, with valid offsets; else error

## Targets
- Qwen2.5-0.5B: 290 tensors; model.embed_tokens.weight is BF16 [151936, 896]; no lm_head.weight (tied to embed). Measured by cargo test.
- Qwen2.5-3B (2 shards via index.json): 434 tensors. Measured by cargo test.
- one test per invariant: a hand-built bad file returns that invariant's error. Measured by cargo test.
- model.norm.weight bytes equal what Python reads at the same offsets. Measured by cargo test against a fixture.
- load time: none (mmap makes open near-instant; real cost shows up at GPU upload in M4)

## Non-goals
- No MoE / partial loading: Later TODO
- No GPU Upload: (M4)
- No Writing safetensors files
- No Quantized dtypes (anything other than BF16/F16/F32)
- No loader performance benchmark

## Open questions
