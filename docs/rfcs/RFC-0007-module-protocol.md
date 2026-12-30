# RFC-0007: Module protocol and parameter naming

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M2

## Summary

A layer is a plain struct that implements the pure trait `bt.nn.Module`: enumerate parameters by dotted name, and accept a tensor for a name. `forward` is a method on each concrete layer, not a trait method, because trait methods cannot declare effects. Parameter names equal the Hugging Face checkpoint keys, so loading needs no rename table.

## Motivation

PRD FR 1 requires `nn` layer names and parameter keys such as `model.layers.{i}.self_attn.q_proj.weight` to match PyTorch conventions "with zero offline weight renaming". PyTorch finds parameters by reflection over attributes and dispatches `forward` dynamically. The pinned language offers neither: it rejects `needs` on trait methods (LANG-1) and has no trait objects.

## Goals

- `named_parameters` output equals the checkpoint key set for supported architectures.
- A user can define a composite module in a few lines, with field names that become key segments.
- Loading validates every shape before any tensor is stored.

## Non-Goals

- Heterogeneous containers such as `nn.Sequential` over arbitrary layers.
- Hooks, buffers, train/eval mode, and `state_dict` saving. No v0.1 layer behaves differently in training.

## Proposed Design

### Trait

```blood
namespace bt.nn

pub struct ParamSpec { pub name: str, pub shape: Vec<u64> }

pub trait Module {
    /// Appends one spec per parameter, in declaration order. Names start with `prefix`.
    fn named_parameters(m: Self, prefix: str, mut out: Vec<ParamSpec>) -> ()

    /// Stores `t` under `name`, relative to this module. Fails when the name or shape is wrong.
    fn assign(mut m: Self, name: str, move t: bt.Tensor) -> () fails { ParamError }
}

@derive(Show, Eq) pub enum ParamError {
    UnknownName { name: str }
    ShapeMismatch { name: str, want: Vec<u64>, got: Vec<u64> }
}
```

- **MOD-1.** `assign` accepts exactly the names that `named_parameters("")` lists.
- **MOD-2.** `assign` on a wrong name or shape leaves the module unchanged.
- **MOD-3.** Names use `.` between segments. List fields contribute their index: `layers.0.`.

### Layers

```blood
namespace bt.nn

/// weight: [out_features, in_features]
pub struct Linear { pub weight: bt.Tensor, pub bias: Option<bt.Tensor> }
/// weight: [num_embeddings, embedding_dim]
pub struct Embedding { pub weight: bt.Tensor }
/// weight: [dim]
pub struct RMSNorm { pub weight: bt.Tensor, pub eps: f32 }
pub struct LayerNorm { pub weight: Option<bt.Tensor>, pub bias: Option<bt.Tensor>, pub eps: f32, dim: u64 }
/// Holds no parameters. inv_freq has head_dim / 2 entries.
pub struct RotaryEmbedding { priv inv_freq: Vec<f32> }

pub fn Linear.new(in_features: u64, out_features: u64, bias: bool) -> Linear fails { bt.TensorError }
pub fn Linear.forward<A: bt.AsView>(m: Linear, x: A) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }
pub fn Linear.forward_into(m: Linear, x: [f32], mut out: [f32], mut tmp: [f32]) -> () needs { bt.Device }

pub fn Embedding.new(num_embeddings: u64, embedding_dim: u64) -> Embedding fails { bt.TensorError }
pub fn Embedding.forward(m: Embedding, ids: [u32]) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }
pub fn Embedding.forward_into(m: Embedding, id: u32, mut out: [f32]) -> ()

pub fn RMSNorm.new(dim: u64, eps: f32) -> RMSNorm fails { bt.TensorError }
pub fn RMSNorm.forward<A: bt.AsView>(m: RMSNorm, x: A) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }
pub fn RMSNorm.forward_into(m: RMSNorm, x: [f32], mut out: [f32]) -> ()

pub fn LayerNorm.new(dim: u64, eps: f32, affine: bool) -> LayerNorm fails { bt.TensorError }
pub fn LayerNorm.forward<A: bt.AsView>(m: LayerNorm, x: A) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }

pub fn RotaryEmbedding.new(head_dim: u64, theta: f64) -> RotaryEmbedding requires head_dim % 2 == 0
/// Fills cos and sin (each head_dim long) for one position.
pub fn RotaryEmbedding.at(m: RotaryEmbedding, position: u64, mut cos: [f32], mut sin: [f32]) -> ()
```

Constructors fill weights with zeros. Initialization schemes are out of scope because v0.1 loads trained weights; the autograd smoke test sets its own.

`forward` is the PyTorch-shaped path: it validates shapes, allocates its result, and records when autograd is enabled. `forward_into` is the inference path: it writes to caller-owned memory, allocates nothing, and never records. Where both exist, `forward` calls the same kernel, so their values are equal in bits.

### Functional

```blood
namespace bt.nn.functional

@derive(Copy, Eq, Show) pub enum Approximate { None, Tanh }

pub fn linear<A: bt.AsView, W: bt.AsView>(x: A, weight: W, bias: Option<bt.Tensor>) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }
pub fn softmax<A: bt.AsView>(x: A, dim: i64) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }
pub fn silu<A: bt.AsView>(x: A) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }
pub fn gelu<A: bt.AsView>(x: A, approximate: Approximate) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }

/// q: [.., t, d], k and v: [.., s, d]. `is_causal` requires t == s.
pub fn scaled_dot_product_attention<Q: bt.AsView, K: bt.AsView, V: bt.AsView>(q: Q, k: K, v: V, is_causal: bool) -> bt.Tensor needs { bt.Device, bt.Autograd } fails { bt.TensorError }
```

Tensor arithmetic is in the namespace of `Tensor`, and in the module `nn` because it uses kernels: `bt.add`, `bt.sub`, `bt.mul`, `bt.matmul`, `bt.sum`, `bt.mean`, with `dim: Option<i64>` and `keepdim: bool` for reductions, matching PyTorch semantics.

```blood
namespace bt

pub fn add<A: AsView, B: AsView>(a: A, b: B) -> Tensor needs { Device, Autograd } fails { TensorError }
pub fn sub<A: AsView, B: AsView>(a: A, b: B) -> Tensor needs { Device, Autograd } fails { TensorError }
pub fn mul<A: AsView, B: AsView>(a: A, b: B) -> Tensor needs { Device, Autograd } fails { TensorError }
pub fn matmul<A: AsView, B: AsView>(a: A, b: B) -> Tensor needs { Device, Autograd } fails { TensorError }
pub fn sum<A: AsView>(a: A, dim: Option<i64>, keepdim: bool) -> Tensor needs { Device, Autograd } fails { TensorError }
pub fn mean<A: AsView>(a: A, dim: Option<i64>, keepdim: bool) -> Tensor needs { Device, Autograd } fails { TensorError }
```

### Composite modules

A composite implements the trait by delegating. Two helpers remove the repetition:

```blood
namespace bt.nn

pub fn child_parameters<M: Module>(m: M, prefix: str, field: str, mut out: Vec<ParamSpec>) -> ()
/// Returns the remainder of `name` when its first segment is `field`.
pub fn strip_field(name: str, field: str) -> Option<str>
```

### Failure modes

| Failure | Response |
|---|---|
| Checkpoint key not in the module | `UnknownName`, reported by the loader as `UnexpectedTensor` |
| Wrong shape | `ShapeMismatch` with both shapes |
| A composite forgets to delegate a field | MOD-1 test fails for that module |

## Alternatives Considered

- **`forward` in the trait with effects passed as arguments.** Would restore polymorphism. Rejected: it hides effects in ordinary parameters, against FR 3, and generic code over `forward` has no user in v0.1.
- **`Module` as a service with one layer per network module.** The compiler's own suggestion for effectful interfaces. Rejected: a network holds many instances of the same layer type, and a service resolves to one instance per scope.
- **A `@derive(bt.nn.Module)` macro.** Would remove delegation code. Deferred: the derive API is pre-alpha, and v0.1 has five composite types.
- **A flat map from name to tensor.** Simplest loader. Rejected: every forward pass would do string lookups and shape checks.

## Drawbacks

- Generic code cannot call `forward` on "any module".
- Composite modules carry about ten lines of delegation.

## Migration / Rollout

The trait and `Linear` land first with MOD-1 tests; other layers follow independently.

## Testing Strategy

- MOD-1, MOD-2 for each layer and composite.
- `Llama.named_parameters` equals the key set and shapes in the committed safetensors headers of both reference checkpoints.
- Parity: each layer's `forward` against PyTorch at absolute tolerance 1e-5, with and without bias.
- `forward` equals `forward_into` in bits.
- `softmax` on `dim` values -1, 0, and a middle axis; out-of-range `dim` returns `DimOutOfRange`.

## Open Questions

- **OQ-2.** Should a derive replace hand-written delegation? Owner: AbdelStark. Resolution: revisit when v0.2 adds architectures; not needed for v0.1.

## References

- PRD FR 1, section 2.
- PyTorch `torch.nn.Module.named_parameters`.
- [RFC-0009](RFC-0009-checkpoint-loading.md), [RFC-0011](RFC-0011-llama-qwen2-architecture.md).
