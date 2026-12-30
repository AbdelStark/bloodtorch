# 07 Testing strategy

## Layers

| Layer | Question it answers | Where | Gate |
|---|---|---|---|
| Proofs | Do the index and mask definitions have the stated properties? | `spec/` | `spec` |
| Unit | Does each function meet its contract, including every failure? | `*_tests.blood` beside the source | `core` |
| Property | Does it hold for inputs nobody chose? | Same files, with seeded tapes | `core` |
| Exact differential | Is the optimized kernel equal to the reference, and native to wasm? | `lib/ops`, `wasm` harness | `core`, `wasm` |
| Tolerance differential | Does the reference match Lean and PyTorch? | Parity tool | `parity` |
| Model | Do real checkpoints give reference tokens? | Parity tool, `llm` | `model` |
| Interface | Do the CLI, wasm ABI, and page behave as specified? | `cli`, `wasm`, `site` tests | `core`, `wasm`, `site` |
| Meta | Do the gates fail when they should? | Scheduled negative fixtures | scheduled |

Errors should be found at the lowest layer that can find them. When a model test fails, the fix includes a test at the layer that missed it.

## Rules

- **TST-1.** Every error variant has a test that triggers it.
- **TST-2.** Every invariant in the [index](03-data-model.md#invariant-index) has at least one test whose name starts with its identifier. A policy check compares the two lists.
- **TST-3.** Tests use no network. Model tests read a digest-checked cache.
- **TST-4.** Property tests print a seed and replay token on failure. A failure found in CI becomes a pinned regression case.
- **TST-5.** No test is retried automatically. A flaky test is a defect.
- **TST-6.** Tests with zero cases fail.
- **TST-7.** Numeric tests run in release mode, since that is what ships, and additionally in debug mode on a schedule.

## Numerical inputs

Random inputs are drawn from three generators: uniform in [-1, 1] for tolerance tests; mixed magnitudes from 1e-30 to 1e30 for exact tests; and a list of special values, which are signed zeros, the smallest subnormal, the largest finite value, infinities, and NaN.

Lengths include 0, 1, 15, 16, 17, 31, 32, 33, and the sizes used by the reference models, because the reduction tree changes behavior at multiples of 16.

## Suites

| Suite | Content | Defined in |
|---|---|---|
| `ops` | At least three shapes per operation, each dtype | [RFC-0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md#testing-strategy) |
| `grads` | PyTorch gradients and central differences | [RFC-0006](../rfcs/RFC-0006-autograd-tape.md#testing-strategy) |
| `lean` | Traces from the specification | [RFC-0013](../rfcs/RFC-0013-lean-spec-and-proofs.md#trace-emitter) |
| `tokenizer` | 400 or more strings for two tokenizers | [RFC-0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md#testing-strategy) |
| `corrupt` | One file per loader rule | [RFC-0009](../rfcs/RFC-0009-checkpoint-loading.md#testing-strategy) |
| `tiny` | Random two-layer models covering each configuration switch | [RFC-0011](../rfcs/RFC-0011-llama-qwen2-architecture.md#testing-strategy) |
| `llm` | Eight prompts per checkpoint: English, code, Chinese, French, arithmetic, a list, a system message, and a 512-token context | [RFC-0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) |

## Evaluation hygiene

- Prompts in the `llm` suite are fixed before the model runs. A failing prompt is not replaced. The admission rule looks only at the reference's logit gap.
- Tolerances change under rule ISO-2, in a pull request that shows measured data.
- Goldens record producer, version, platform, and command.

## Compile-fail tests

The type system carries part of the specification, so rejected programs are tested. Each fixture is a small package with an expected diagnostic code: a dropped `KvCache`, use after close, a key slice held across a write, `std.Unsafe` in the core, an undeclared service, and a missing provider.

## Coverage

The project sets no line-coverage target. Completeness is checked by TST-1 and TST-2, which tie tests to specified behavior.

## Failure triage

A parity failure is examined in this order: fixture digest, then reference kernel against Lean, then reference against optimized kernel, then native against wasm. The first disagreement locates the defect. For a model failure, `--trace` output is compared layer by layer, and the first layer outside its budget is the place to look.
