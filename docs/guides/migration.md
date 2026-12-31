# Migration from PyTorch

Names follow PyTorch where the language allows it. This guide lists the equivalents, the differences caused by Blood, and pairs of snippets that print the same results.

The checker extracts every fenced `python` and `blood` block from this file. Each Blood snippet is a complete program. Each Python snippet runs in the pinned tools environment. Pairs that print are compared.

```sh
uv run --locked --directory tools python snippets.py
```

## Equivalents

### Constructors

| PyTorch | bloodtorch |
|---|---|
| `torch.zeros(2, 3)` | `bt.zeros([2, 3])?` |
| `torch.ones(2, 3)` | `bt.ones([2, 3])?` |
| `torch.full((2, 3), 0.5)` | `bt.full([2, 3], 0.5)?` |
| `torch.arange(4)` | `bt.arange(4)?` |
| `torch.tensor([[1., 2.], [3., 4.]])` | `bt.tensor([1.0, 2.0, 3.0, 4.0], [2, 2])?` |

### Operations

| PyTorch | bloodtorch |
|---|---|
| `a + b` | `bt.add(a, b)?` |
| `a - b` | `bt.sub(a, b)?` |
| `a * b` | `bt.mul(a, b)?` |
| `a @ b` | `bt.matmul(a, b)?` |
| `a.sum(dim=-1, keepdim=True)` | `bt.sum(a, .Some(-1), true)?` |
| `a.mean(dim=-1, keepdim=False)` | `bt.mean(a, .Some(-1), false)?` |
| `torch.cat([a, b], dim=0)` | `bt.cat([a, b], 0)?` |
| `a.reshape(2, 3)` | `bt.reshape(a, [2, 3])?` |
| `a.transpose(0, 1)` | `bt.TensorView.transpose(a.as_view(), 0, 1)?` |
| `a.view(2, 3)` | `bt.TensorView.view(a.as_view(), [2, 3])?` |
| `F.linear(x, w, b)` | `bt.nn.functional.linear(x, w, .Some(b))?` |
| `F.softmax(x, dim=-1)` | `bt.nn.functional.softmax(x, -1)?` |
| `F.silu(x)` | `bt.nn.functional.silu(x)?` |
| `F.gelu(x)` | `bt.nn.functional.gelu(x, .None)?` |
| `F.scaled_dot_product_attention(q, k, v, is_causal=True)` | `bt.nn.functional.scaled_dot_product_attention(q, k, v, true)?` |

### Layers

| PyTorch | bloodtorch |
|---|---|
| `nn.Linear(16, 32, bias=False)` | `bt.nn.Linear.new(16, 32, false)?` |
| `layer(x)` | `layer.forward(x)?` |
| `nn.Embedding(32, 16)` | `bt.nn.Embedding.new(32, 16)?` |
| `nn.RMSNorm(16, eps=1e-5)` | `bt.nn.RMSNorm.new(16, 1e-5)?` |
| `nn.LayerNorm(16, eps=1e-5)` | `bt.nn.LayerNorm.new(16, 1e-5, true)?` |

### Autograd

| PyTorch | bloodtorch |
|---|---|
| `x.requires_grad_(True)` | `bt.requires_grad(x)` |
| `with torch.no_grad():` | `provide { bt.Autograd.NoGrad } { ... }` |
| `loss.backward(); x.grad` | `let g = bt.backward(loss)?; g.wrt(x)` |

### Randomness

| PyTorch | bloodtorch |
|---|---|
| `torch.manual_seed(0)` | `provide { bt.Rng.Replay(0) } { ... }` |

The streams are not the same as PyTorch. Equal seeds, prompts, and settings give equal ids inside bloodtorch.

## Differences caused by the language

| Id | Constraint | What you write |
|---|---|---|
| LANG-1 | Trait methods cannot declare effects | `forward` is a method on the concrete layer, not on `Module` |
| LANG-2 | A stored closure cannot capture | `backward` returns `Grads`; there is no `.grad` field |
| LANG-3 | No operator overloading | `bt.add(a, b)`, not `a + b` |
| LANG-4 | No mutable globals | Seed and recording are `provide` layers |
| LANG-5 | Names are fully qualified | The public namespace is `bt` |
| LANG-6 | No `bf16` primitive | Checkpoints store `bf16` as `u16` bit patterns |
| LANG-7 | WebAssembly is single-threaded | Version 0.1 kernels use one thread on every target |

## Other differences

These are listed in [the public API](../spec/02-public-api.md#differences-from-pytorch). They are not discovered at runtime.

| PyTorch | bloodtorch | Cause |
|---|---|---|
| `x.transpose(1, 2)` returns a tensor | Returns `TensorView` | Borrowing is visible in types |
| `x.reshape(...)` may alias | Always owned | One return type |
| `torch.tensor` nested lists | Flat data plus a shape | No literals of varying nesting depth |
| Default arguments | Written out | Functions have no default parameters |
| `sum` without `dim` | `bt.sum(a, .None, false)` | Optional values are explicit |
| `F.linear` refuses mixed dtypes | Promotes them | Half-precision weights take `f32` activations |
| Attention broadcasts batch dimensions | Leading dimensions must match | The fused kernel walks one batch index |
| A scalar `sum(0)` | `DimOutOfRange` | A scalar has no dimensions |

A name that exists in PyTorch has the same argument order and meaning here, or it is not provided (API-1).

## Side by side

Python:

```python
import torch
import torch.nn.functional as F

x = torch.ones(2, 3)
w = torch.ones(4, 3)
with torch.no_grad():
    y = F.silu(F.linear(x, w))
print(list(y.shape))
```

bloodtorch:

```blood
namespace snippet

pub fn main() -> u8 needs { std.sys.Stdio } {
    try {
        provide { bt.Device.CpuHost, bt.Autograd.NoGrad } {
            let x = bt.ones([2, 3])?
            let w = bt.ones([4, 3])?
            let y = bt.nn.functional.silu(bt.nn.functional.linear(x, w, .None)?)?
            std.sys.Stdio.write_out("${bt.shape(y)}\n")?
        }
        0
    } catch { _ => 1 }
}
```

Python:

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
loss = (x * x).sum()
loss.backward()
print(x.grad.tolist())
```

bloodtorch:

```blood
namespace snippet

pub fn main() -> u8 needs { std.sys.Stdio } {
    try {
        provide { bt.Device.CpuHost, bt.Autograd.Record } {
            let x = bt.requires_grad(bt.tensor([1.0, 2.0, 3.0], [3])?)
            let loss = bt.sum(bt.mul(x, x)?, .None, false)?
            let grads = bt.backward(loss)?
            let dx = grads.wrt(x) ?? fail std.NotFound {}
            std.sys.Stdio.write_out("${bt.to_vec(dx)}\n")?
        }
        0
    } catch { _ => 1 }
}
```

Python:

```python
import torch

a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
print(a.sum(dim=-1, keepdim=True).reshape(-1).tolist())
print(list(a.transpose(0, 1).shape))
```

bloodtorch:

```blood
namespace snippet

pub fn main() -> u8 needs { std.sys.Stdio } {
    try {
        provide { bt.Device.CpuHost, bt.Autograd.NoGrad } {
            let a = bt.reshape(bt.arange(6)?, [2, 3])?
            let summed = bt.sum(a, .Some(-1), true)?
            std.sys.Stdio.write_out("${bt.to_vec(summed)}\n")?
            let turned = a.as_view().transpose(0, 1)?
            std.sys.Stdio.write_out("${bt.shape(turned)}\n")?
        }
        0
    } catch { _ => 1 }
}
```
