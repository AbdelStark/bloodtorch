# RFC-0013: Lean 4 executable specification and proofs

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M1

## Summary

`spec/` is a Lean 4 project with no dependency outside the Lean distribution. It defines layouts, broadcasting, and causal attention over a generic scalar, proves the PRD's three properties with no `sorry`, and evaluates the same definitions at `Float32` to emit golden traces. Proofs cover index arithmetic and structure. They do not cover floating-point error, and the project says so wherever it cites them.

## Motivation

PRD FR 7 requires proofs of strided bounds, zero causal weight, and broadcast associativity, plus a clean `lake build`. PRD section 2 also requires the specification to be executable. A specification that is proved but never run can differ from the code, and one that is run but not proved gives no guarantee.

## Goals

- One definition serves both the proof and the trace.
- Clean build in under five minutes on a CI runner.
- An automated check that no proof depends on `sorry` or an added axiom.

## Non-Goals

- Verifying the Blood code itself. The link between model and code is differential testing.
- Bounds on floating-point error; proofs about `exp`, `sin`, or softmax summing to one.
- Performance. Traces use small shapes.

## Proposed Design

### Project

```text
spec/
  lean-toolchain          leanprover/lean4:v4.37.0
  lakefile.toml           library BloodTorchSpec, executable emit
  BloodTorchSpec/
    Layout.lean           Axis, Valid, position, span, contiguous, permute, narrow
    Broadcast.lean        dim, shape
    Scalar.lean           class Scalar and the Float32 instance
    Ops.lean              sum tree, dot, softmax, rmsNorm, layerNorm, silu, gelu, rope, matmul
    Attention.lean        causal weights, grouped-query attention
    Decoder.lean          one decoder layer and a tiny model
    Theorems.lean         the public theorem list
    Audit.lean            axiom check
  Emit.lean               trace emitter
```

### Theorems

These are deliverables, under these names in namespace `BloodTorchSpec`. Draft proofs of all rows marked "proved" were checked while writing this RFC ([source](../spec/evidence/ViewBounds.lean)).

| Name | Statement | Draft |
|---|---|---|
| `in_bounds` | If `offset + span axes < len` and the index is valid, then `offset + position axes index < len` | proved |
| `span_perm` | Permuting axes preserves `span`; covers `transpose` and `permute` | proved |
| `span_contiguous` | For positive dimensions, `span (contiguous dims) + 1 = numel dims`; covers `reshape` | proved |
| `narrow_in_bounds` | `narrow` with `start + len <= dim` and `0 < len` preserves the bound | to prove |
| `broadcast_position_in_bounds` | Giving stride 0 to an expanded axis of size 1 preserves the bound | to prove |
| `dim_assoc`, `shape_assoc` | Broadcasting is associative, including which inputs fail | proved |
| `shape_comm` | Broadcasting is commutative | to prove |
| `causal` | For `i < j`, the attention weight from `i` to `j` is `0` | proved |
| `causal_prefix` | Row `i` of attention output depends only on inputs at positions `<= i` | to prove |

Associativity is stated over `Option`, so it includes failure: if one grouping is incompatible, the other is too.

Zero-size dimensions need separate treatment. `Valid` is unsatisfiable when a dimension is 0, so `in_bounds` holds vacuously, while `span_contiguous` requires positive dimensions. [RFC-0003](RFC-0003-tensor-dtype-and-views.md) invariant TEN-1 mirrors this split.

### Scalars

```text
class Scalar (α : Type) extends Zero α, One α, Add α, Sub α, Mul α, Div α, Neg α, Max α where
  exp : α → α
  sqrt : α → α
  sin : α → α
  cos : α → α
  tanh : α → α
  erf : α → α
  pow : α → α → α
  ofNat : Nat → α
```

`Max` is needed by softmax, and `pow` by the rotary frequencies.

Definitions are generic over `Scalar`. Theorems use only the structure, so they hold for every instance, including `Float32`. The distribution provides no `erf` for `Float32`, so the instance implements one in `Float` with a documented error bound and rounds.

The causal weight is defined by a condition on indices that yields literal zero, not by adding a large negative number before the exponential. This is what makes `causal` provable for floating-point instances, and it is the definition the kernel implements.

### Trace emitter

`lake exe emit --out <dir>` writes traces in the format of [RFC-0014](RFC-0014-golden-traces-and-differential-testing.md). Inputs come from a fixed linear congruential generator defined in `Emit.lean`, scaled to [-1, 1]. Output is byte-identical between runs on one platform.

Cases: every operation in `Ops.lean` on at least three shapes; grouped-query attention with 4 query and 2 KV heads at 1, 2, and 8 positions; one decoder layer and a two-layer model with hidden size 16.

### Audit

`Audit.lean` runs `#print axioms` for every public theorem. CI compares the output with a committed list whose entries may contain only `propext`, `Classical.choice`, and `Quot.sound`. A `sorry` appears there as `sorryAx`, including when it is buried in a lemma. CI also searches the sources for `sorry`, `admit`, `axiom`, and `native_decide`.

### Failure modes

| Failure | Response |
|---|---|
| A proof breaks on a Lean upgrade | The toolchain is pinned; upgrades are separate pull requests |
| Model and kernel disagree | The differential gate fails and names the operation and index. The Lean definition is presumed right until shown otherwise; changing it follows [RFC-0017](RFC-0017-ci-gates-isolation-and-site.md) |
| `Float32` functions differ among platforms | Traces are generated once and committed. CI regenerates them and compares at 1e-6 |

## Alternatives Considered

- **Depend on Mathlib.** Offers real analysis and stronger tactics. Rejected: the v0.1 theorems need only natural-number arithmetic, and Mathlib adds a large dependency that must match the Lean version.
- **Model over real numbers.** Permits theorems such as softmax summing to one. Rejected: real numbers in Lean are not executable, so the traces would need a second definition.
- **State contracts in Blood with `pkg/verify`.** Useful for tests and used in them. Rejected as the proof vehicle: the PRD requires Lean, and upstream documents contracts as run-time checks.

## Drawbacks

- The theorems concern the model. A reader could mistake them for proofs about the library. The site must state the distinction ([RFC-0017](RFC-0017-ci-gates-isolation-and-site.md)).
- Contributors need a second toolchain to change semantics.

## Migration / Rollout

First deliverable of the project, starting from the draft proofs. `spec/` becomes read-only for kernel work once traces are committed.

## Testing Strategy

- `lake build` with warnings as errors.
- Axiom audit and forbidden-word search. A fixture with a hidden `sorry` must make the audit fail.
- `#guard` checks for concrete values: `shape [3, 1] [1, 4]`, incompatible `[2] [3]`, zero-size cases, and a 2 by 3 transpose.
- Emitted traces satisfy the JSON schema and pass the PyTorch comparison.

## Open Questions

None.

## References

- PRD FR 7, FR 8, milestone M1.
- [Feasibility evidence](../spec/11-feasibility-evidence.md).
