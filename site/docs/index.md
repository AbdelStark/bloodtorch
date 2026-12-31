# bloodtorch

bloodtorch is a tensor and neural-network library in [Blood](https://github.com/anomalyco/blood). It follows the names of PyTorch, so you can read it if you know PyTorch. It follows the rules of Blood, so a function says in its signature what it needs and how it can fail.

> [!WARNING]
> bloodtorch is pre-alpha. The command line and the browser playground can generate text from SmolLM2-135M-Instruct. It is an independent project. It is not affiliated with PyTorch, and at least one other project uses the same name.

## What version 0.1 is for

Take an unmodified Llama or Qwen2 checkpoint from Hugging Face, load it, and generate text from a prompt, on a CPU or in a browser. The parts are built one by one, and [Status](status.md) says which ones exist.

## The ideas

- **Same names.** `bt.nn.Linear`, `bt.nn.functional.silu`, `model.layers.0.self_attn.q_proj.weight`. A checkpoint loads without renaming anything.
- **Declared effects.** A function that computes needs a `Device`. A function that autograd may record needs `Autograd`. A function without `needs` can do neither.
- **References for the numbers.** Every operation is compared with PyTorch and with a model in Lean 4.
- **Files are untrusted.** A checkpoint is checked before a single tensor is stored.

## Where to go

| You want to | Read |
|---|---|
| Watch a mask being computed | [The demo](demo.md) |
| Install it | [Installation](../../docs/guides/installation.md) |
| Learn the library | [Tensors](tensors.md), [Modules](../../docs/guides/modules.md), [Services](../../docs/guides/services.md), [Loading](../../docs/guides/loading.md), [Generation](../../docs/guides/generation.md) |
| Translate from PyTorch | [Migration from PyTorch](../../docs/guides/migration.md) |
| Know how far to trust the numbers | [Accuracy](accuracy.md), [Lean parity](../../docs/guides/lean-parity.md) |
| Work on bloodtorch | [Development](../../docs/development.md) |
| Look up an error | [Error codes](../../docs/error-codes.md) |
