# Mission: Understand and Finish Helios

## Why

Build Helios into a correct, reproducible single-GPU LLM serving prototype while
understanding every important inference concept well enough to implement, debug,
benchmark, and explain the system without treating the model as a black box.

## Success looks like

- Trace one request from chat messages to tokens, GPU tensors, sampled output, and SSE.
- Explain attention, prefill, decoding, KV caching, batching, and scheduling from first principles.
- Distinguish real GPU behavior in Helios from simulations and unimplemented architecture.
- Implement and test the remaining v0.1 milestones with evidence-based tradeoffs.

## Constraints

- Explain concepts at undergraduate computer-science level before introducing jargon.
- Target a single consumer NVIDIA GPU and one PyTorch/Hugging Face backend for v0.1.
- Prefer small, testable increments over a production-scale serving architecture.

## Out of scope

- A LAN chatbot product
- Training or fine-tuning a foundation model
- Distributed or multi-GPU inference
- Custom CUDA/GGUF kernels before the Python serving path is correct
