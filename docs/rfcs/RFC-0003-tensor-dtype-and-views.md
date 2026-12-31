# RFC-0003: Tensor, dtype, and view representation

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M2

## Summary

`bt.Tensor` owns one contiguous buffer of `f32`, `f16`, or `bf16` elements plus a `Layout` of dimensions, strides, and offset. `bt.TensorView` borrows a tensor's storage under another layout. Shape operations return views in constant time; arithmetic returns new tensors. Both types satisfy one trait, `bt.AsView`, so an operation is written once and accepts either.

## Motivation

PRD section 2 asks for familiar constructors and operations over `f32`, `f16`, and `bf16`, with `f32` accumulation. PRD FR 7 requires proofs that strided indexing stays in bounds, which needs one definition of layout shared by the Lean model and the library. PyTorch tensors share storage through reference counting. Blood has no hidden reference counting, so sharing has to be a borrow the ownership checker can see.

## Goals

- `reshape`, `transpose`, `permute`, and `narrow` never copy when the result is expressible as a stride change.
- Half-precision weights are stored at two bytes per element and never expanded as a whole model.
- A layout that could index out of bounds cannot be constructed.

## Non-Goals

- Integer, boolean, quantized, or `f64` tensors. Token ids are `[u32]` slices.
- Negative strides, and in-place mutation through a view.
- Automatic device placement. A tensor is host memory on every v0.1 target.

## Proposed Design

### Types

```blood
namespace bt

pub const MAX_RANK: u64 = 6

@derive(Copy, Eq, Show) pub enum DType { F32, F16, Bf16 }

/// `dims[rank..]` are 1 and `strides[rank..]` are 0. Strides count elements, not bytes.
@derive(Copy, Eq) pub struct Layout {
    priv dims: [u64; 6]
    priv strides: [u64; 6]
    priv rank: u64
    priv offset: u64
}

/// `Bf16` holds raw bit patterns: the language has no `bf16` primitive.
pub enum Storage { F32(Vec<f32>), F16(Vec<f16>), Bf16(Vec<u16>) }

/// Conversions for `Bf16` elements. `f16` has them in the standard library.
pub fn bf16_to_f32(bits: u16) -> f32
pub fn f32_to_bf16(x: f32) -> u16

pub struct Tensor {
    priv storage: Storage
    priv layout: Layout
    priv node: Option<bt.autograd.NodeId>
}

@derive(Copy) pub struct TensorView {
    priv storage: view Storage
    priv layout: Layout
    /// Tape position of the tensor that this borrows from.
    priv node: Option<bt.autograd.NodeId>
    /// Whether a shape operation made this view.
    priv derived: bool
}

pub trait AsView { fn as_view(t: Self) -> TensorView }

@derive(Show, Eq) pub enum TensorError {
    ShapeMismatch { op: str, lhs: Vec<u64>, rhs: Vec<u64> }
    RankMismatch { op: str, want: u64, got: u64 }
    DimOutOfRange { op: str, dim: i64, rank: u64 }
    NumelMismatch { op: str, want: u64, got: u64 }
    RankTooLarge { got: u64 }
    SizeOverflow { op: str }
}
```

### Invariants

- **TEN-1 (bounds).** For every `Tensor` and `TensorView` with no zero dimension, `offset + sum((dims[i] - 1) * strides[i]) < storage.len()`. If any dimension is zero, no element is read.
- **TEN-2 (closed construction).** `Layout` fields are private to namespace `bt`. The only constructors are `Layout.contiguous` and the shape operations below, each of which preserves TEN-1.
- **TEN-3 (overflow).** The product of dimensions is computed with checked multiplication. Overflow fails with `SizeOverflow`; it never wraps and never traps.
- **TEN-4 (immutability).** No public function writes through a `TensorView`.

TEN-1 is the statement proved in Lean ([RFC-0013](RFC-0013-lean-spec-and-proofs.md)).

### Construction and access

```blood
namespace bt

pub fn zeros(shape: [u64]) -> Tensor fails { TensorError }
pub fn ones(shape: [u64]) -> Tensor fails { TensorError }
pub fn full(shape: [u64], value: f32) -> Tensor fails { TensorError }
pub fn arange(end: u64) -> Tensor fails { TensorError }
pub fn tensor(move data: Vec<f32>, shape: [u64]) -> Tensor fails { TensorError }
pub fn from_storage(move data: Storage, shape: [u64]) -> Tensor fails { TensorError }

pub fn shape<A: AsView>(a: A) -> Vec<u64>
pub fn numel<A: AsView>(a: A) -> u64
pub fn dtype<A: AsView>(a: A) -> DType
pub fn is_contiguous<A: AsView>(a: A) -> bool
pub fn item<A: AsView>(a: A) -> f32 fails { TensorError }
pub fn to_vec<A: AsView>(a: A) -> Vec<f32>
```

`to_vec` widens to `f32` and returns elements in row-major logical order.

### Shape operations

```blood
namespace bt

/// Zero-copy. Fails with NumelMismatch unless the input is contiguous and element counts agree.
pub fn TensorView.view(t: TensorView, shape: [u64]) -> TensorView fails { TensorError }
pub fn TensorView.transpose(t: TensorView, dim0: i64, dim1: i64) -> TensorView fails { TensorError }
pub fn TensorView.permute(t: TensorView, dims: [i64]) -> TensorView fails { TensorError }
pub fn TensorView.narrow(t: TensorView, dim: i64, start: u64, len: u64) -> TensorView fails { TensorError }
pub fn TensorView.unsqueeze(t: TensorView, dim: i64) -> TensorView fails { TensorError }

/// The three below return tensors that own their elements, and so record themselves for autograd.
pub fn reshape<A: AsView>(a: A, shape: [u64]) -> Tensor needs { Autograd } fails { TensorError }
pub fn contiguous<A: AsView>(a: A) -> Tensor needs { Autograd }
pub fn cat(parts: [Tensor], dim: i64) -> Tensor needs { Autograd } fails { TensorError }
pub fn broadcast_shape(a: [u64], b: [u64]) -> Vec<u64> fails { TensorError }
pub fn promote_types(a: DType, b: DType) -> DType
```

Dimension arguments follow PyTorch: `-rank <= dim < rank`, negative values count from the end. `reshape` returns an owned tensor in both cases, because a function cannot return "a borrow or an owner" under one type; the zero-copy form is `view`.

The operations on `TensorView` have no `needs` clause and record nothing. A view keeps the tape position of its tensor, and the first differentiable operation that uses the view records its layout ([RFC-0006](RFC-0006-autograd-tape.md#types)).

### Broadcasting

Shapes align at the last dimension. Two sizes `x` and `y` combine to `x` when equal, to the other when one is 1, and otherwise fail with `ShapeMismatch`. A size of 0 combines with 0 or 1. A broadcast axis gets stride 0, so no data is copied.

### Dtype promotion

| Operands | Result |
|---|---|
| Same dtype | That dtype |
| `F16` with `Bf16` | `F32`, as in PyTorch |
| `F32` with any | `F32` |

Arithmetic kernels accumulate in `f32` and round once when the result dtype is half precision. Narrowing to `bf16` rounds to nearest, ties to even. Model code produces `F32` activations; half precision is a storage format for weights.

### Failure modes

| Failure | Response |
|---|---|
| Shape mismatch | Typed `TensorError` naming the operation and both shapes |
| Mixed dtypes | Not an error: the operation promotes or converts |
| Use of a view after its owner moves | Compile error from the ownership checker |
| Rank above 6 | `RankTooLarge` |
| Out-of-bounds index through a defect | Runtime `bounds_check` trap; release builds keep the check |

## Alternatives Considered

- **Reference-counted storage** using `std.sync.Shared`. Matches PyTorch exactly. Rejected: `Shared` is linear and must be released explicitly, so each intermediate tensor would need manual cleanup, and atomic counts would sit on every operation.
- **Rank as a type parameter.** Moves rank errors to compile time. Rejected: Blood has no const-generic arithmetic to type `permute` or `cat`, and checkpoint shapes are known only at run time.
- **A generic `Tensor<T>`.** Rejected: the dtype is read from the checkpoint at run time, and without trait objects a model struct could not hold layers of mixed dtype.
- **Expand all weights to `f32` at load.** Simplifies kernels. Rejected: it doubles memory, from 269 MB to 538 MB for the reference checkpoint, against PRD section 6.

## Drawbacks

- Two tensor types where PyTorch has one. `AsView` hides this in function arguments but not in struct fields or return types.
- A tied weight cannot be stored twice; [RFC-0011](RFC-0011-llama-qwen2-architecture.md) handles tying in the model.
- `Layout` is 112 bytes and copied by value.

## Migration / Rollout

First module after the workspace skeleton. All fields are private, so the representation can change without breaking callers.

## Testing Strategy

- Property: for random shapes of rank 0 to 6 and random sequences of `transpose`, `permute`, `narrow`, and `unsqueeze`, `to_vec` equals a naive index-by-index reference.
- Property: `broadcast_shape` agrees with the Lean definition on random pairs, including sizes 0 and 1.
- Unit: every `TensorError` variant has a test that triggers it.
- Unit: all 65,536 `bf16` and all 65,536 `f16` patterns widen to the values recorded from PyTorch, bit for bit, with NaNs compared as a class.
- Unit: `f32` to `bf16` rounding on halfway cases, subnormals, and overflow to infinity.
- Allocation: `transpose`, `permute`, `narrow`, and `view` leave `std.perf.heap_allocs()` unchanged.

## Open Questions

None.

## References

- PRD section 2, FR 1, FR 7.
- PyTorch documentation, "Tensor Views" and "Broadcasting semantics".
- [Data model](../spec/03-data-model.md), [RFC-0004](RFC-0004-numerical-contract-and-kernels.md).
