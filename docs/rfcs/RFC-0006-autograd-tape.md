# RFC-0006: Reverse-mode autograd tape

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M2

## Summary

Differentiable operations append a data record to a tape owned by the installed `Autograd` layer. `backward` consumes the tape and returns a gradient table keyed by node. Backward rules are cases of one `match`, not stored closures, and gradients are returned values, not fields mutated on tensors.

## Motivation

PRD section 2 requires an `Autograd` effect with reverse-mode tapes for core operations, tested on small layers, with `no_grad` for inference. PRD FR 3 forbids implicit tape mutation. PyTorch stores a backward closure per node; the pinned language does not allow a stored closure to capture values (LANG-2 in [RFC-0001](RFC-0001-language-target-and-toolchain-pin.md)).

## Goals

- Correct first-order gradients for the operations listed below.
- No effect on inference builds.
- Enough support for a one-layer SGD smoke test.

## Non-Goals

- Higher-order gradients, gradient checkpointing, custom user-defined operations.
- Training performance. Backward rules use reference kernels where no optimized form exists.
- An optimizer library. The SGD update lives in a test.

## Proposed Design

### Types

```blood
namespace bt.autograd

@derive(Copy, Eq, Hash, Show) pub struct NodeId { priv ix: u32 }

@derive(Copy, Eq, Show) pub enum Gelu { Erf, Tanh }

/// Each case stores exactly the values its backward rule reads.
pub enum TapeOp {
    Leaf
    Add { a: Option<NodeId>, b: Option<NodeId>, a_shape: Vec<u64>, b_shape: Vec<u64> }
    Sub { a: Option<NodeId>, b: Option<NodeId>, a_shape: Vec<u64>, b_shape: Vec<u64> }
    Mul { a: Option<NodeId>, b: Option<NodeId>, a_val: bt.Tensor, b_val: bt.Tensor }
    MatMul { a: Option<NodeId>, b: Option<NodeId>, a_val: bt.Tensor, b_val: bt.Tensor }
    Sum { a: Option<NodeId>, a_shape: Vec<u64>, dim: Option<u64> }
    Mean { a: Option<NodeId>, a_shape: Vec<u64>, dim: Option<u64> }
    /// Any sequence of shape operations. The output element at an index is the input element at
    /// `layout.position(index)`, counted in row-major order.
    View { a: Option<NodeId>, layout: bt.Layout }
    Cat { parts: Vec<Option<NodeId>>, sizes: Vec<u64>, dim: u64 }
    Softmax { a: Option<NodeId>, out: bt.Tensor }
    Silu { a: Option<NodeId>, a_val: bt.Tensor }
    Gelu { a: Option<NodeId>, a_val: bt.Tensor, kind: Gelu }
    RmsNorm { a: Option<NodeId>, w: Option<NodeId>, a_val: bt.Tensor, w_val: bt.Tensor, eps: f32 }
    LayerNorm { a: Option<NodeId>, w: Option<NodeId>, b: Option<NodeId>, a_val: bt.Tensor, w_val: bt.Tensor, eps: f32 }
    Embedding { w: Option<NodeId>, ids: Vec<u32>, w_shape: Vec<u64> }
    Rope { a: Option<NodeId>, cos: bt.Tensor, sin: bt.Tensor }
}

pub struct TapeEntry { op: TapeOp, shape: Vec<u64> }
/// Positions continue from the tape before it: `first` is that of the first entry.
pub struct Tape { first: u32, entries: Vec<TapeEntry> }

pub struct Grads { priv by_node: Map<NodeId, bt.Tensor> }

@derive(Show, Eq) pub enum AutogradError {
    NotScalar { shape: Vec<u64> }
    NotRecorded
    NodeOutOfRange { ix: u32, len: u64 }
}

pub fn Grads.wrt(g: Grads, t: bt.Tensor) -> Option<view bt.Tensor> from { g }
```

### Entry points

```blood
namespace bt

/// Registers `t` as a leaf on the current tape. A no-op under NoGrad.
pub fn requires_grad(move t: Tensor) -> Tensor needs { Autograd }

/// Consumes the current tape. `loss` must hold exactly one element.
pub fn backward(loss: Tensor) -> bt.autograd.Grads needs { Device, Autograd } fails { bt.autograd.AutogradError, TensorError }
```

### Invariants

- **AG-1 (order).** An operation's inputs have smaller node indices than the operation. One reverse pass is therefore a valid topological order.
- **AG-2 (consumption).** `backward` takes the tape. A second call without new recording fails with `NotRecorded`; there is no `retain_graph`.
- **AG-3 (broadcast).** The gradient for an input has that input's shape. Broadcast axes are summed.
- **AG-4 (accumulation).** A node used more than once receives the sum of its contributions, added in decreasing order of the consuming node.

### Backward rules

`g` is the gradient of the output.

| Operation | Gradient |
|---|---|
| Add, Sub | `g`, and `g` or `-g`, reduced to each input's shape |
| Mul | `g * b`, `g * a`, reduced |
| MatMul | `g @ b^T`, `a^T @ g`, reduced over batch axes |
| Sum, Mean | `g` broadcast, divided by the count for Mean |
| View | Each element of `g` added at its position in a zero tensor of the input's shape |
| Cat | The part of `g` that came from each input |
| Softmax with output `p` | `p * (g - sum(g * p))` along the last axis |
| Silu | `g * s * (1 + x * (1 - s))`, `s = sigmoid(x)` |
| Gelu | Derivative of the selected form |
| RmsNorm with `r = 1/sqrt(mean(x*x) + eps)` | `w*g*r - x * r^3 * mean(w*g*x)`; for `w`: `g*x*r` summed over leading axes |
| LayerNorm | Standard rule for normalized `x`, plus `w` and `b` |
| Embedding | Rows of `g` added into the rows named by `ids`; repeats accumulate |
| Rope | Inverse rotation: `g * cos - rotate_half(g) * sin` |

An operation is recorded only if one of its inputs is. `linear` records the product and the sum that it equals, with the transposed weight as a `View`. `softmax` along another dimension records the last-dimension form between two `View` entries. A 1-D input of `matmul` or `linear` is recorded as a matrix with one row or column, so `MatMul` always has at least two dimensions.

Attention is composed of these operations when recording. The fused `attend` kernel is inference-only, so `scaled_dot_product_attention` selects the composed path when `Autograd.enabled()`.

### Failure modes

| Failure | Response |
|---|---|
| Loss is not a scalar | `NotScalar` |
| `backward` under `NoGrad`, or on an unrecorded tensor | `NotRecorded` |
| A tensor of a consumed tape used with the next one, such as a parameter that was not registered again | `NodeOutOfRange`: its position is before `first` |
| A tensor from another `Record` layer | `NodeOutOfRange` when detectable. RISK: an index that is in range for the wrong tape is not detected; nested `Record` layers are documented as unsupported and the smoke tests use one |

## Alternatives Considered

- **A case for each shape operation.** Rejected: views would have to record themselves, which would give every shape operation a `needs` clause and an allocation. One layout describes any sequence of them.
- **Closures per node.** The PyTorch design. Rejected: not expressible (LANG-2).
- **A `.grad` field mutated by `backward`.** More familiar. Rejected: it needs shared mutable tensors, which ownership forbids, and is the implicit mutation FR 3 prohibits. The migration guide shows `grads.wrt(w)` beside `w.grad`.
- **Source transformation using derive macros.** Rejected: derives operate on declarations, not function bodies.

## Drawbacks

- Adding an operation means editing the enum, the recorder, and the backward `match`. Exhaustiveness checking makes an omission a compile error.
- Saved operands are cloned. A training step uses more memory than PyTorch's shared storage.

## Migration / Rollout

Lands after the operations it differentiates. Inference milestones do not depend on it.

## Testing Strategy

- Numerical check, per operation: central differences with step 1e-3 evaluated in `f32` on inputs in [-1, 1]; relative error at most 1e-2.
- Exact check, per operation: gradients against PyTorch goldens at absolute tolerance 1e-5.
- Broadcast: `Add` and `Mul` of `[3, 1]` with `[1, 4]` return gradients of the input shapes.
- Accumulation: `x.mul(x)` yields `2x`; an embedding with repeated ids accumulates.
- Smoke: 50 SGD steps on a `Linear(4, 1)` regression reduce the loss at least tenfold.
- `backward` twice returns `NotRecorded`.

## Open Questions

None.

## References

- PRD section 2, FR 3, milestone M2.
- [RFC-0005](RFC-0005-services-as-effects.md), [RFC-0004](RFC-0004-numerical-contract-and-kernels.md).
