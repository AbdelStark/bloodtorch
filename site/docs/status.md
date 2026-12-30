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
| Tokenizer | Byte-level BPE, ChatML templates, streaming decode |
| Generation | A session over token ids, with greedy and top-p sampling |
| Command line | `bloodtorch run` loads a local checkpoint and writes generated text |
| KV cache | A linear cache that must be consumed |
| Specification | Lean model with theorems about layouts, broadcasting and the causal mask |
| WebAssembly | Model ABI that loads a checkpoint and pulls generated text |
| Playground | SmolLM2-135M-Instruct in the browser, with download, local files, and timings |

## Specified, not built

| Part | Design |
|---|---|
| HTTPS download | [RFC-0009](../../docs/rfcs/RFC-0009-checkpoint-loading.md) |
| Published benchmark page | [RFC-0016](../../docs/rfcs/RFC-0016-benchmark-harness.md) |

The [implementation tracker](../../docs/roadmap/IMPLEMENTATION.md) lists the work items in order.

## Not planned for 0.1

Training at scale, GPUs, threads and compatibility with Python code.
