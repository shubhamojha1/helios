## Future: Custom Q4_K_M Dequantization Kernel

Replace llama-cpp-python engine with direct GGUF weight loading + custom CUDA dequant kernel.

### What
Write a CUDA kernel that reads raw Q4_K_M blocks (256-element super-blocks: 
2x float16 scales + 12 bytes sub-scales + 128 bytes 4-bit weights) and outputs 
float16 tensors usable in a PyTorch attention forward pass.

### Why
- Eliminates llama.cpp dependency entirely
- Own the full compute path: dequant → attention → KV cache
- True concurrent batching becomes possible
- Real CUDA kernel = actual inference engine, not a wrapper

### Entry point
`csrc/dequant_q4km.cu` — start by reading raw tensor bytes via `gguf.GGUFReader`,
verify layout matches Q4_K_M spec, then write the kernel.

### Prerequisite
Finish PyTorch-based attention forward pass first (Llama path). 
The engine interface stays identical — only swap what's under prefill() and decode_step().