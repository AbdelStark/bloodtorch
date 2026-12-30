# Status

As of 2026-12-30. If this page, the [changelog](../../CHANGELOG.md) and the [issues](https://github.com/AbdelStark/bloodtorch/issues) differ, the issues are right.

## Works today

| Part | State |
|---|---|
| Tensors | Shapes, views, broadcasting, `f32`, `f16` and `bf16` storage |
| Kernels | Matrix product, softmax, SiLU, GELU, norms, rotary positions, causal attention |
| Layers | `Linear`, `Embedding`, `RMSNorm`, `LayerNorm`, `RotaryEmbedding` |
| Autograd | `bt.backward`, checked against the gradients of PyTorch |
| Checkpoints | Header and shard validation, `config.json`, loading into a module |
| Models | Llama and Qwen2: loading and the forward pass, compared with PyTorch on small models |
| Generation | A session over token ids, with greedy and top-p sampling |
| KV cache | A linear cache that must be consumed |
| Specification | Lean model with theorems about layouts, broadcasting and the causal mask |

## Specified, not built

| Part | Design |
|---|---|
| Tokenizer and chat templates | [RFC-0010](../../docs/rfcs/RFC-0010-tokenizer-and-chat-templates.md) |
| Text from a prompt, and the command line | [RFC-0012](../../docs/rfcs/RFC-0012-generation-sampling-and-cli.md) |
| Browser playground | [RFC-0015](../../docs/rfcs/RFC-0015-wasm-abi-and-playground.md) |
| Published benchmarks. No speed is claimed until they exist | [RFC-0016](../../docs/rfcs/RFC-0016-benchmark-harness.md) |

The [implementation tracker](../../docs/roadmap/IMPLEMENTATION.md) lists the work items in order.

## Not planned for 0.1

Training at scale, GPUs, threads and compatibility with Python code.
