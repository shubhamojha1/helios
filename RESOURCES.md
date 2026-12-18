# LLM Inference and Serving Resources

## Knowledge

- [Paper: _Attention Is All You Need_ — Vaswani et al.](https://arxiv.org/abs/1706.03762)
  The original Transformer paper. Use for: scaled dot-product attention, multi-head attention, positional information, and feed-forward blocks.
- [Qwen2 Technical Report — Qwen Team](https://arxiv.org/abs/2407.10671)
  Primary architecture source for the model family loaded by Helios. Use for: grouped-query attention, RoPE, RMSNorm, and SwiGLU.
- [Qwen2.5 Technical Report — Qwen Team](https://arxiv.org/abs/2412.15115)
  Primary report for the specific Qwen2.5 generation used in the workspace. Use for: model-family context and capabilities.
- [Hugging Face: Caching](https://huggingface.co/docs/transformers/main/cache_explanation)
  Concrete tensor-level explanation of `DynamicCache`. Use for: KV shapes, masks, cache growth, and custom generation loops.
- [Hugging Face: Writing a chat template](https://huggingface.co/docs/transformers/main/chat_templating_writing)
  Official guide to converting role-tagged messages into model-specific control tokens. Use for: replacing Helios's Mistral-only prompt formatter.
- [Paper: _Orca: A Distributed Serving System for Transformer-Based Generative Models_](https://www.usenix.org/conference/osdi22/presentation/yu)
  Primary serving-systems source. Use for: iteration-level scheduling and why static request batches waste capacity.
- [Paper: _Efficient Memory Management for Large Language Model Serving with PagedAttention_](https://arxiv.org/abs/2309.06180)
  Primary vLLM/PagedAttention source. Use for: real paged KV-cache allocation, fragmentation, sharing, and serving throughput.
- [PyTorch: `torch.no_grad`](https://docs.pytorch.org/docs/stable/generated/torch.no_grad.html)
  Official inference-mode reference. Use for: understanding why Helios does not construct training gradients during model forward passes.

## Wisdom (Communities)

- [vLLM GitHub discussions](https://github.com/vllm-project/vllm/discussions)
  Practitioner discussion around real serving behavior. Use for: validating scheduler and cache design assumptions after reading the papers.
- [Hugging Face Transformers GitHub](https://github.com/huggingface/transformers)
  Source and issue tracker for the cache APIs Helios currently manipulates. Use for: version-specific `DynamicCache` behavior.

## Gaps

- A stable, version-pinned Transformers reference matching the exact version Helios will support after dependency cleanup.
- A hardware-specific profiling guide for the project's RTX 4070 benchmark environment.
