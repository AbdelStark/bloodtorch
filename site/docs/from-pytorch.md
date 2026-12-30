# From PyTorch

The names are the same where they can be. This page lists the differences that you will meet first.

## Side by side

| PyTorch | bloodtorch |
|---|---|
| `torch.zeros(2, 3)` | `bt.zeros([2, 3])?` |
| `torch.tensor(data).view(2, 3)` | `bt.tensor(data, [2, 3])?` |
| `a + b` | `bt.add(a, b)?` |
| `a @ b` | `bt.matmul(a, b)?` |
| `x.sum(-1, keepdim=True)` | `bt.sum(x, .Some(-1), true)?` |
| `F.softmax(x, dim=-1)` | `bt.nn.functional.softmax(x, -1)?` |
| `nn.Linear(16, 32, bias=False)` | `bt.nn.Linear.new(16, 32, false)?` |
| `layer(x)` | `layer.forward(x)?` |
| `with torch.no_grad():` | `provide { bt.Autograd.NoGrad } { ... }` |
| `model.named_parameters()` | `m.named_parameters("", mut out)` |

## What is different

- **Errors are values.** A wrong shape is a `TensorError`, and the caller passes it on with `?` or handles it.
- **No operators on tensors.** Blood has no operator overloading, so `a + b` is `bt.add(a, b)`.
- **Layers start with zeros.** `Linear.new` does not draw random weights. They come from a checkpoint.
- **A module lists its parameters itself.** PyTorch finds them through reflection. Here a type implements `named_parameters` and `assign`.
- **`forward` is not part of the trait.** Trait methods cannot declare effects in Blood, so each layer has its own.
- **One thread.** Kernels use one thread on every target in version 0.1.

The reasons are in [RFC-0001](../../docs/rfcs/RFC-0001-language-target-and-toolchain-pin.md) and [RFC-0007](../../docs/rfcs/RFC-0007-module-protocol.md).

## What has no counterpart yet

There is no optimizer, no data loader and no GPU. The backward pass is specified, and today only the recording exists.
