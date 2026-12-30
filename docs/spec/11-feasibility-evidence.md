# 11 Feasibility evidence

Claims about the language and the reference models were checked before the RFCs were accepted. This appendix records what was run, what was observed, and what remains unmeasured. Timings are single runs or small sets on one machine, and justify orders of magnitude only.

## Environment

2026-12-30. Apple M4 Max, macOS 26. Blood 0.0.28 release archive, checksum verified. Node 24.22.1. Lean 4.37.0. The WebAssembly probes were linked with Clang and `wasm-ld` from a Zig 0.17.1 distribution, because the machine's system compiler has no WebAssembly backend. CI will use the distribution's LLVM packages.

## Language

| Probe | Result | Used by |
|---|---|---|
| Trait method declaring `needs` | Rejected: "traits are strictly pure" | RFC-0007 |
| Pure trait with `named_parameters` and `assign`, generic function over it | Compiles, runs | RFC-0007 |
| Tape as an enum in a stateful layer; `NoGrad` layer | Records two entries; records none | RFC-0005, RFC-0006 |
| Pure layer provided from a non-root function | Compiles, runs | RFC-0005 |
| `linear struct` cache opened, written, closed | Compiles, runs | RFC-0008 |
| Linear value not consumed | Rejected: `linear_not_consumed` | RFC-0008 |
| Function returning a mutable slice | Rejected: no mutable return type | RFC-0008 |
| Copyable view struct holding `view Storage`, trait returning it | Compiles, runs | RFC-0003 |
| `std.Unsafe` in a package without `ffi` | Rejected: `service_wiring` | RFC-0002 |
| Namespace `bt` in package `bloodtorch` | Compiles and runs in one workspace. Refused when the package is fetched | RFC-0002 |
| JSON decoding with optional, null, and unknown fields | Works | RFC-0009 |
| GPT-2 and Qwen2.5 split patterns in the regex package | Expected pieces for contractions, digits, newlines, accented and Japanese text, and U+3000 | RFC-0010 |

Every `blood` interface block in RFC-0003 to RFC-0012 and RFC-0015 was extracted, given stub bodies, and accepted by `blood check` as one workspace with the package boundaries of RFC-0002.

## Numerics

[`parity_probe.blood`](evidence/parity_probe.blood) folds the result bits of the NUM-1 dot product over 1,539 random elements, and of `exp`, `tanh`, `sin`, and `erf` at 1,539 points each, into one 64-bit value.

| Target | Fingerprint |
|---|---|
| arm64 native | 2575953179898346814 |
| wasm32 in Node | 2575953179898346814 |

The CI fingerprint in `bt.ops.fingerprint` also covers every kernel and `cos`. Pull request 173 reported the same value on all three targets:

| Target | Fingerprint |
|---|---|
| arm64 native | 6378266249168343634 |
| x86-64 native | 6378266249168343634 |
| wasm32 in Node | 6378266249168343634 |

Not measured: other browsers' engines.

## Speed

200,000 dot products of 1,536 elements, four `f32x4` accumulators, 614 million floating-point operations:

| Kernel | Native | WebAssembly |
|---|---|---|
| Multiply, then add | 18 to 22 ms | 85 to 94 ms |
| Fused multiply-add | 21 to 25 ms | about 680 ms, scaled from 2,000 repetitions |

A separate probe with 576 by 1,536 weights that exceed the first-level cache gave 17.6 to 24.6 GFLOP/s for a vectorized `f32` product and 2.0 to 2.4 GFLOP/s for a scalar loop. Widening `bf16` ran at 16 billion elements per second on one cached row.

## WebAssembly

- A module exporting C-ABI functions and importing one host function linked, instantiated, and wrote into a buffer the host filled. The `u64` offset arrived as a `BigInt`.
- An export that needs an `extern service` installed a layer built on it and called code that needs only the abstract service.
- A linear value stored in `std.hot` was updated by two calls and closed by a third. Calls with the closed handle and with an invented handle returned the error status without a trap.
- The modules exported `memory`, `__wasm_call_ctors`, `blood_alloc`, `blood_free`, and `__blood_last_trap_ptr` in addition to their own functions.

## Proofs

[`ViewBounds.lean`](evidence/ViewBounds.lean) checks in about two seconds without Mathlib. Its theorems depend only on `propext`, `Classical.choice`, and `Quot.sound`.

## Reference checkpoints

Read from Hugging Face on the same date: configuration files, tokenizer files, and safetensors headers obtained by range request. Findings that changed the design:

- `generation_config.json` of Qwen2.5-0.5B-Instruct sets `repetition_penalty` to 1.1 (RFC-0012).
- Neither header contains `lm_head.weight`; both models tie it (RFC-0011).
- Qwen2.5 has bias tensors for the query, key, and value projections only, and its `config.json` does not say so (RFC-0009).
- Qwen2.5 has 151,936 embedding rows and 151,665 defined tokens (RFC-0010).
- The download endpoint allows cross-origin range requests (RFC-0015).
