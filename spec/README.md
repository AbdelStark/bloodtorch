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
| `causal` | For `i < j`, the attention weight from position `i` to position `j` is `0` |
| `causal_prefix` | Row `i` of the attention output depends only on inputs at positions up to `i` |

The attention theorems hold for every `Scalar`, including `Float32`: the weight is the literal zero, chosen by comparing indices.

`span_contiguous` needs positive dimensions, and `in_bounds` holds vacuously without them. `not_valid_of_zero_dim` covers the remaining case.

## What is executed

Operations are defined once over the class `Scalar` and evaluated at `Float32`. Each follows the [definition table of RFC-0004](../docs/rfcs/RFC-0004-numerical-contract-and-kernels.md#definitions), including evaluation order.

| Definition in `Ops.lean` and `Attention.lean` | Kernel in `bt.ops` |
|---|---|
| `sum` | The NUM-1 reduction inside every kernel |
| `dot`, `linear`, `matmul` | The same names |
| `softmax` | `softmax` |
| `rmsNorm`, `layerNorm` | `rms_norm`, `layer_norm` |
| `silu` | `silu` |
| `gelu`, `geluTanh` | `gelu` with `tanh_approx` false and true |
| `rope` | `rope` |
| `attend` | `attend` |
| `ropeAngles` | `bt.nn.RotaryEmbedding`, before cosine and sine |

The kernels use their own `exp`, `tanh`, `sin`, `cos`, and `erf`, and `Float32` in Lean uses those of the C library, so the two agree within tolerance T-OP, not in bits. Lean has no `erf`; `Scalar.lean` implements it in double precision and states its error.

### Decoder

`Decoder.lean` evaluates a model of the Llama family on a whole sequence and returns the value at every probe point of [RFC-0011](../docs/rfcs/RFC-0011-llama-qwen2-architecture.md#probe-points): `embed`, `layers.{i}.input_layernorm`, `layers.{i}.self_attn`, `layers.{i}.mlp`, `layers.{i}`, `norm`, and `logits`.

The tests and traces use one configuration:

| Setting | Value |
|---|---|
| Layers | 2 |
| Hidden size, intermediate size | 16, 32 |
| Query heads, key and value heads, head width | 4, 2, 4 |
| Vocabulary | 32 |
| Rotary base, normalization epsilon | 10000, 1e-5 |
| Bias, tied output | none |

## Golden traces

`fixtures/lean/` holds the values of every operation, attention, one decoder layer, and the two-layer model, in the format [`trace.v1`](../docs/schemas/README.md). Inputs come from a generator with a fixed seed per file. After a change to a definition, regenerate the traces and their digests:

```sh
(cd spec && lake exe emit --out ../fixtures/lean)
uv run --directory tools python fixtures.py --record lean "lean 4.37.0" "cd spec && lake exe emit --out ../fixtures/lean"
```

`broadcast_shape.json` is a table rather than an operation on data: each row of its inputs is a pair of shapes with at most three dimensions of sizes 0 to 3, padded in front with -1, and the same row of the output is their broadcast shape, or -2 if they are incompatible.

Two runs on one platform write the same bytes. Another platform may differ in the last bits, because `exp`, `sin`, `cos`, `tanh`, and `pow` come from its C library, and in the `platform` field. Projection weights of the layer and the model are drawn from [-1/4, 1/4], which keeps activations near one, where the absolute tolerance T-OP is meaningful.

## Checks

The `spec` gate runs these commands from the repository root:

```sh
(cd spec && lake build)
python3 tools/ci/test_spec_audit.py
python3 tools/ci/spec_audit.py
(cd spec && lake exe emit --out /tmp/lean-traces)
uv run --directory tools python compare_traces.py ../fixtures/lean /tmp/lean-traces
```

The audit prints the axioms behind every theorem in `Theorems.lean` and compares them with `axioms.txt`. Only `propext`, `Classical.choice`, and `Quot.sound`, the standard axioms of Lean, are allowed. An unproved lemma appears as `sorryAx` and fails, however deep it is. The words `sorry`, `admit`, `axiom`, and `native_decide` may not occur in any source, including comments. After adding a theorem, print it in `Audit.lean`, run `python3 tools/ci/spec_audit.py --update`, and review the difference.

The regenerated traces must have the committed inputs bit for bit and the committed outputs within 1e-6, since the C library differs among platforms.
