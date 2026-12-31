# 02 Public API

## Surface

Supported API is every `pub` item in namespace `bt` and its children, except `bt.ops.reference` and items documented as internal. The RFCs hold the authoritative signatures:

| Area | Items | Source |
|---|---|---|
| Tensor | `Tensor`, `TensorView`, `AsView`, `DType`, `Layout`, `Storage`, `bf16` conversions, constructors, shape operations, `promote_types` | [RFC-0003](../rfcs/RFC-0003-tensor-dtype-and-views.md) |
| Arithmetic | `add`, `sub`, `mul`, `matmul`, `sum`, `mean` | [RFC-0007](../rfcs/RFC-0007-module-protocol.md) |
| Services | `Device`, `Autograd`, `Rng`, `HubIO`, `Probe` and their core layers | [RFC-0005](../rfcs/RFC-0005-services-as-effects.md) |
| Autograd | `requires_grad`, `backward`, `Grads` | [RFC-0006](../rfcs/RFC-0006-autograd-tape.md) |
| Layers | `nn.Module`, `Linear`, `Embedding`, `RMSNorm`, `LayerNorm`, `RotaryEmbedding`, `nn.functional.*` | [RFC-0007](../rfcs/RFC-0007-module-protocol.md) |
| Decode state | `KvCache`, `BufferPool`, `Scratch` | [RFC-0008](../rfcs/RFC-0008-kv-cache-and-buffer-pool.md) |
| Loading | `hub.load_into`, `hub.parse_header`, `hub.parse_config`, `hub.Tokenizer`, `hub.ChatFormat` | [RFC-0009](../rfcs/RFC-0009-checkpoint-loading.md), [RFC-0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) |
| Models | `models.llama.Llama`, `models.Session`, sampling | [RFC-0011](../rfcs/RFC-0011-llama-qwen2-architecture.md), [RFC-0012](../rfcs/RFC-0012-generation-sampling-and-cli.md) |

Also public and versioned: the [command line](../rfcs/RFC-0012-generation-sampling-and-cli.md#command-line), the [wasm ABI](../rfcs/RFC-0015-wasm-abi-and-playground.md#exports), and the [JSON schemas](03-data-model.md#versioned-schemas).

## Conventions

- **API-1.** A name that exists in PyTorch has the same meaning, argument order, and default here, or is not provided. Differences are listed below, not discovered.
- **API-2.** Functions that can fail on caller input declare `fails`. They do not trap.
- **API-3.** Effects appear in `needs`. A function without the clause reads and writes nothing outside its arguments.
- **API-4.** Dimension arguments are `i64` and accept negative values. Sizes are `u64`.
- **API-5.** An item without a documentation comment fails lint.

## Differences from PyTorch

| PyTorch | BloodTorch | Cause |
|---|---|---|
| `a + b`, `a @ b` | `bt.add(a, b)`, `bt.matmul(a, b)` | No operator overloading |
| `x.transpose(1, 2)` returns `Tensor` | Returns `TensorView` | Borrowing is visible in types |
| `x.view(2, 3)` | `x.as_view().view([2, 3])` | Shape operations are defined on the borrowing type |
| `torch.tensor([[1., 2.]])` | `bt.tensor([1.0, 2.0], [1, 2])` | No literals of varying nesting depth |
| `layer(x)` | `layer.forward(x)` | No call overloading |
| `with torch.no_grad():` | `provide { bt.Autograd.NoGrad } { ... }` | Effects are layers |
| `loss.backward(); w.grad` | `let g = bt.backward(loss)?; g.wrt(w)` | Gradients are returned |
| `torch.manual_seed(0)` | `provide { bt.Rng.Replay(0) } { ... }` | No global state; streams differ from PyTorch |
| `x.reshape(...)` may alias | Always owned | One return type |
| `F.softmax(scalar, 0)`, `scalar.sum(0)` | `DimOutOfRange` | A scalar has no dimensions |
| `F.linear` refuses mixed dtypes | Promotes them | Half-precision weights take `f32` activations |
| `F.scaled_dot_product_attention` broadcasts batch dimensions | Leading dimensions must match | The fused kernel walks one batch index |
| Default arguments | Written out | Functions have no default parameters |

## Example

Python:

```python
import torch
import torch.nn.functional as F

x = torch.ones(2, 3)
w = torch.ones(4, 3)
with torch.no_grad():
    y = F.silu(F.linear(x, w))
print(y.shape)
```

BloodTorch:

```text
fn demo() -> bt.Tensor fails { bt.TensorError } {
    let x = bt.ones([2, 3])?
    let w = bt.ones([4, 3])?
    provide { bt.Device.CpuHost, bt.Autograd.NoGrad } {
        let y = bt.nn.functional.linear(x, w, .None)?
        bt.nn.functional.silu(y)?
    }
}
```

## Stability

| Level | Applies to | Promise in 0.x |
|---|---|---|
| Stable | Command line, JSON schemas, wasm ABI | Changes only with a new schema or ABI version |
| Evolving | Everything else in `bt` | May change in a minor release, with a changelog entry and migration note |
| Internal | `priv` items, `pub` items whose comment starts with "Internal.", `bt.ops.reference`, `fixtures/` layout | None |

The deprecation process is in [09](09-release-and-versioning.md#deprecation).

## Failure modes

| Misuse | Result |
|---|---|
| Missing service at the root | Compile error |
| Wrong shape, dtype, or dimension | `TensorError` |
| Forgotten `close` on a linear value | Compile error |
| Violated `requires` on a kernel | Trap; kernels are a low-level API and document their conditions |
