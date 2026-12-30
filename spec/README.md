# Lean specification

An executable model of the index arithmetic and operations of BloodTorch, with proofs of their structural properties ([RFC-0013](../docs/rfcs/RFC-0013-lean-spec-and-proofs.md)). It depends on nothing outside the Lean distribution.

```sh
cd spec && lake build
```

`elan` installs the toolchain named in `lean-toolchain`. Warnings are errors, and `sorry` is a warning, so a build without errors contains no unfinished proof.

## What is proved

**The theorems are about this model, not about the Blood code.** Differential tests connect the two: the kernels must reproduce the values this model computes. Nothing here bounds floating-point error.

| Theorem | Statement |
|---|---|
| `in_bounds` | If `offset + span axes < len`, every valid index reads inside a buffer of `len` elements. This is invariant TEN-1 |
| `span_perm` | Permuting axes preserves `span`, so `transpose` and `permute` preserve TEN-1 |
| `span_contiguous` | With positive dimensions, a contiguous layout reaches exactly the last element, so `reshape` satisfies TEN-1 |
| `narrow_in_bounds` | `narrow` with `start + len <= dim` and `0 < len` preserves TEN-1 |
| `broadcast_position_in_bounds` | An index into a broadcast layout, whose expanded axes have stride 0, reads inside the original buffer |
| `not_valid_of_zero_dim` | A layout with a zero-size dimension has no valid index, so nothing is read |
| `dim_assoc`, `shape_assoc` | Broadcasting is associative, including which inputs fail |
| `shape_comm` | Broadcasting is commutative |
| `expand_dims` | Expanding a layout yields the requested shape whenever its own shape broadcasts to it |

`span_contiguous` needs positive dimensions, and `in_bounds` holds vacuously without them. `not_valid_of_zero_dim` covers the remaining case.
