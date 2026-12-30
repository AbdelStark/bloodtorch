# RFC-0004: Numerical contract and kernels

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M2

## Summary

Every kernel computes a floating-point result that is a function of its inputs alone: not of the target, tile size, or vector width. This holds because the reduction order is part of the specification (sixteen virtual lanes and a fixed combining tree), fused multiply-add is banned, and tiling never splits a reduction. Native and WebAssembly builds therefore produce identical bits, and optimization is testable by equality.

## Motivation

PRD section 1 names "silent numeric drift during kernel optimizations" as a core problem, and FR 8 requires every kernel change to stay within tolerance of two references. Tolerances alone let drift accumulate: ten changes that each move results by half the budget all pass until the eleventh fails. If optimized kernels must equal a simple reference bit for bit, the tolerance budget is spent once, on the difference between BloodTorch and PyTorch.

Measurements on the pinned compiler support this ([evidence](../spec/11-feasibility-evidence.md)): the lane-structured dot product and the `std.f32` functions `exp`, `tanh`, `sin`, and `erf` returned identical bits on arm64 and in WebAssembly for the 1,539 inputs tried. With equal accumulator counts, fused multiply-add ran about 8 times slower than multiply-then-add in WebAssembly, because baseline SIMD128 has no such instruction.

## Goals

- Bit-identical results across `aarch64`, `x86_64`, and `wasm32` for the same inputs.
- Kernels fast enough to meet the [performance budget](../spec/08-performance-budget.md) on one thread.
- A reference implementation simple enough to review against the Lean model.

## Non-Goals

- Bit equality with PyTorch. PyTorch's own results vary with CPU and thread count.
- Multithreaded kernels in v0.1.
- Calling an external BLAS.

## Proposed Design

### Numerical rules

- **NUM-1 (reduction order).** A sum of `n` terms uses 16 accumulators initialized to `+0.0`. Term `i` is added to accumulator `i mod 16` for `i < n - n mod 16`. Let `v[j] = (s[j] + s[j+4]) + (s[j+8] + s[j+12])` for `j` in `0..4`. The sum is `(v[0] + v[1]) + (v[2] + v[3])`, after which the remaining `n mod 16` terms are added in index order.
- **NUM-2 (no fusion).** Kernels never call `fma`. The language guarantees `a * b + c` rounds twice.
- **NUM-3 (target independence).** For equal inputs, every kernel returns equal bits on every supported target. NaN payloads are excluded.
- **NUM-4 (tiling).** Tiling splits only output rows and columns. The index being reduced is never split.
- **NUM-5 (accumulation dtype).** Half-precision operands are widened exactly to `f32` before arithmetic. No arithmetic occurs in `f16`.
- **NUM-6 (transcendentals).** Kernels use only `std.f32` functions implemented in Blood. They never call a host math library.

Sixteen lanes equal four `f32x4`, two `f32x8`, or one `f32x16` registers, so each target can use its natural width while computing the same expression.

### Kernel set

Kernels are free functions over slices. They do not allocate, do not need a service, and validate lengths with `requires`.

```blood
namespace bt.ops

/// One operand row, in whichever dtype the weights are stored.
@derive(Copy) pub enum Row { F32([f32]), F16([f16]), Bf16([u16]) }

pub fn dot(a: [f32], b: [f32]) -> f32 requires a.len() == b.len()
pub fn widen(src: Row, mut dst: [f32]) -> ()

/// out[i, j] = dot(x[i, ..], w[j, ..]); x is m*k, w is n*k, out is m*n, all row-major.
pub fn linear(x: [f32], w: Row, bias: Option<[f32]>, mut out: [f32], mut tmp: [f32], k: u64) -> ()
pub fn matmul(a: [f32], b: [f32], mut out: [f32], m: u64, k: u64, n: u64) -> ()

/// Row-wise over the last axis of length `d`.
pub fn softmax(x: [f32], mut out: [f32], d: u64) -> ()
pub fn rms_norm(x: [f32], weight: Row, eps: f32, mut out: [f32], d: u64) -> ()
pub fn layer_norm(x: [f32], weight: Option<Row>, bias: Option<Row>, eps: f32, mut out: [f32], d: u64) -> ()
pub fn silu(x: [f32], mut out: [f32]) -> ()
pub fn gelu(x: [f32], tanh_approx: bool, mut out: [f32]) -> ()

/// Rotates `x` (heads * head_dim) for one position, split-half convention.
pub fn rope(mut x: [f32], cos: [f32], sin: [f32], head_dim: u64) -> ()

/// One query row against `len` cached rows. Positions beyond `len` are never read.
pub fn attend(q: [f32], keys: [f32], values: [f32], len: u64, head_dim: u64, mut weights: [f32], mut out: [f32]) -> ()
```

### Definitions

| Kernel | Definition |
|---|---|
| `softmax` | `m = max(x)`; `e[i] = exp(x[i] - m)`; `out[i] = e[i] / sum(e)` with the NUM-1 sum |
| `rms_norm` | `x[i] * (1 / sqrt(sum(x*x)/d + eps)) * weight[i]`, evaluated left to right |
| `layer_norm` | Mean, then biased variance, each with the NUM-1 sum; `(x - mean) / sqrt(var + eps)` |
| `silu` | `x * (1 / (1 + exp(-x)))` |
| `gelu` | `0.5 * x * (1 + erf(x / sqrt(2)))`, or the tanh form when `tanh_approx` |
| `rope` | `x * cos + rotate_half(x) * sin`, where `rotate_half` maps halves `(a, b)` to `(-b, a)` |
| `attend` | Scores `dot(q, key[j]) / sqrt(head_dim)` for `j < len`, softmax, then the weighted sum of values, adding rows in increasing `j` |

The causal mask is structural. `attend` receives only positions `0..len`, so future positions have no weight to zero. This matches the Lean definition in [RFC-0013](RFC-0013-lean-spec-and-proofs.md) and avoids adding negative infinity.

### Two implementations

`bt.ops.reference` contains scalar loops that implement NUM-1 with an array of 16 `f32` accumulators. `bt.ops` contains the vectorized versions. Reference code is compiled only into tests and benchmarks. Every optimized kernel must equal its reference in bits.

### Widening strategy

`linear` widens one weight row at a time into the caller's `tmp` buffer, which holds one tile of weight rows and stays in the first-level cache. The widening loop is scalar source that the compiler vectorizes; a probe measured 16 billion elements per second.

### Failure modes

| Failure | Response |
|---|---|
| Length mismatch between slices | `requires_violation` trap. Callers validate shapes first and return `TensorError`, so a trap indicates a library defect |
| NaN or infinity in input | Propagates. The model layer checks final logits and reports `NonFiniteLogits` |
| Compiler release changes code generation | The bit-parity gate fails on the upgrade pull request |

## Alternatives Considered

- **Specify only tolerances.** Common practice; allows any reduction order. Rejected: it cannot distinguish a harmless reordering from an off-by-one that happens to be small, and it gives native and browser builds different outputs.
- **Fused multiply-add on native targets.** Rejected: it breaks NUM-3, and with equal accumulator counts it measured 10 to 20 percent slower than the unfused kernel on the arm64 reference machine.
- **Correctly rounded or exact summation.** Fully order-independent. Rejected: several times slower on the hot path, for a property the fixed tree already provides.
- **The first-party `blas` package.** Exists and is pure Blood. Rejected: its documentation permits providers to reassociate sums, it has no half-precision input, and its reference provider is not optimized.

## Drawbacks

- The reduction tree is frozen. A machine that would prefer 32 lanes cannot use them without a contract change and new goldens.
- `x86_64` equality rests on the compiler emitting IEEE operations, as measured on arm64 and wasm. RISK: `x86_64` was not measured before this RFC. Resolution: the first CI run of the parity gate on `linux-x64`, scheduled in v0.1-M2.

## Migration / Rollout

Reference kernels land first with Lean and PyTorch parity tests. Each optimized kernel replaces its reference in a separate pull request that may not touch `spec/` or `fixtures/` ([RFC-0017](RFC-0017-ci-gates-isolation-and-site.md)).

## Testing Strategy

- Property, per kernel: optimized equals reference bit for bit, for lengths 0 to 67 and for lengths 575, 576, 1536, and 4864, over values that include signed zeros, subnormals, and infinities.
- Differential: reference kernels against Lean and PyTorch traces, absolute tolerance 1e-5 ([RFC-0014](RFC-0014-golden-traces-and-differential-testing.md)).
- Cross-target: one fingerprint hash over every kernel's outputs, compared among `aarch64`, `x86_64`, and `wasm32`.
- Unit: `softmax` of values near 1e4 does not overflow; an all-equal row yields equal weights.
- Allocation: every kernel runs under `@budget(max_heap_allocs: 0)` in a test wrapper.

## Open Questions

None.

## References

- PRD sections 1 and 6, FR 8.
- [Performance budget](../spec/08-performance-budget.md).
- WebAssembly SIMD128 instruction set, which defines fused operations only in the separate relaxed-SIMD extension.
