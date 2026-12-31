# Lean parity

The operations exist twice: as fast kernels in Blood, and as an executable model in Lean 4 that is written to be read. CI runs both on the same inputs and compares the results. This guide shows how to run the comparison, how to read it, and what it does not say.

## Run it

The values that Lean computed are committed in `fixtures/lean/`, so the comparison does not need Lean:

```sh
blood run --release bt.bench.parity.main -- lean
blood run --release bt.bench.parity.main -- lean --case linear/2x16x3
```

A line that starts with `FAIL` names the case, the output, the largest error and its position. [Parity reports](../development.md#parity-reports) explains the format.

The Blood kernels and Lean use different code for `exp`, `sin`, `cos`, `tanh` and `erf`. They agree within the tolerance T-OP of [fixtures/tolerances.json](../../fixtures/tolerances.json), and not in bits. The comparison between a fast kernel and its scalar reference in `lib/ops/reference/` is stricter: it asks for equal bits.

## Change the model

With [elan](https://github.com/leanprover/elan) installed, `lake` fetches the pinned Lean:

```sh
(cd spec && lake build)
```

To add or change an operation:

1. Write the definition in `spec/`, over the class `Scalar`, in the order of evaluation that [RFC-0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md#definitions) gives.
2. Emit the traces and record their digests, with the two commands in the [Lean specification](../../spec/README.md#golden-traces).
3. If no kernel exists yet, list the new cases in `fixtures/pending.json`.
4. Open a pull request with these files only.
5. Change the kernel in a second pull request. It deletes the entries from `fixtures/pending.json`.

The order matters. A pull request that changes a kernel and a reference that judges it is refused, because a wrong kernel could bring its own wrong expected values. The gate has no override.

## What is proved, and what is not

The theorems are about the Lean model. They say that a valid view stays inside its buffer, that broadcasting is associative and commutative, and that attention at a position depends only on that position and earlier ones. [The list](../../spec/README.md#what-is-proved) has each statement.

They say nothing about the Blood code. Parity connects the two, on the inputs that were compared and on no others. They do not bound rounding errors either, because the model computes with the same 32-bit numbers. So write "the kernel agrees with the Lean model on these cases", and never that a kernel is proven.
