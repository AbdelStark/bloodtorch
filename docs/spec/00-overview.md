# 00 Overview

## Thesis

Moving a PyTorch model to a systems language usually fails in one of three ways: the API is unfamiliar, shape and dtype errors appear deep inside a forward pass, or numbers drift as kernels are optimized. BloodTorch addresses each one:

| Failure | Response |
|---|---|
| Unfamiliar API | PyTorch names, argument order, and `dim` and `keepdim` semantics; checkpoint keys used unchanged |
| Late shape errors | The checkpoint, configuration, and model are reconciled before any weight is read; every shape failure is typed and names the operation |
| Silent drift | Reduction order is specified, so an optimized kernel must equal its reference in bits |

The distinguishing claim is the third. Common practice compares optimized kernels with a tolerance. BloodTorch compares them for equality, across targets, and uses tolerances only against external references.

## Users

- A PyTorch developer who wants to run a small language model from a single binary or web page.
- A Blood developer who needs tensor operations without unsafe code.
- A contributor, human or automated, who optimizes a kernel and needs an unambiguous test of correctness.

## Scope of v0.1

In scope, from PRD section 2: tensors and `nn` layers over `f32`, `f16`, and `bf16`; the Hugging Face loader and tokenizer; the Llama and Qwen2 decoder; services for device, autograd, randomness, and I/O; linear cache and buffers; the Lean specification; benchmarks; and the site with its playground.

Reference checkpoints, pinned by revision:

| | SmolLM2-135M-Instruct | Qwen2.5-0.5B-Instruct |
|---|---|---|
| Revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `7ae557604adf67be50417f59c2c2f167def9a775` |
| License | Apache-2.0 | Apache-2.0 |
| Parameters | 134,515,008 | 494,032,768 |
| Data bytes, `bf16` | 269,030,016 | 988,065,536 |
| Layers, hidden, heads, KV heads | 30, 576, 9, 3 | 24, 896, 14, 2 |
| Tied embeddings | yes | yes |
| Role | Primary; browser and benchmarks | Second family; parity only |

## Non-goals

| Excluded | Reason |
|---|---|
| GPU kernels, distributed training, optimizer suites | PRD out of scope |
| Graph compilation, running repository Python | PRD out of scope; the latter is also a security boundary |
| Vision and audio models | PRD defers to v0.2 |
| Compiling user code in the browser | PRD out of scope |
| Integer quantization | Not in the PRD dtype list; would need its own numerical contract |
| Multithreaded kernels | PRD asks for single-node inference and names no threading requirement; wasm has one thread, and one execution path keeps the first contract testable |
| Batching, serving, chat history | No PRD requirement |

## Success criteria

| Id | Criterion | Measured by |
|---|---|---|
| SC-1 | Every theorem in [RFC-0013](../rfcs/RFC-0013-lean-spec-and-proofs.md) proved, no `sorry` | `spec` gate |
| SC-2 | Operations and gradients within 1e-5 of Lean and PyTorch on both targets | `parity` and `wasm` gates |
| SC-3 | 100 percent token-id agreement on the tokenizer suite for both checkpoints | `parity` gate |
| SC-4 | 64 greedy tokens equal the reference for eight prompts per checkpoint | `model` gate |
| SC-5 | Playground generates text in current Chromium, Firefox, and Safari | `site` gate, plus a manual check in Safari per release |
| SC-6 | Benchmarks and documentation published from one gated commit | Deployment job |

Evidence for v0.1.0. The [full run](https://github.com/AbdelStark/bloodtorch/actions/runs/53008452373) has all gates and the nightly jobs on commit `2e53ccf`.

| Id | State | Evidence |
|---|---|---|
| SC-1 | Met | The `spec` gate builds without `sorry` and audits the axioms of [each theorem](../../spec/README.md#what-is-proved) |
| SC-2 | Met | 199 operation, 60 Lean and 51 gradient cases on arm64 and x86-64, none pending. The same cases in WebAssembly since [#237](https://github.com/AbdelStark/bloodtorch/pull/237) |
| SC-3 | Met | 500 texts with equal ids for both checkpoints on arm64, x86-64 and in WebAssembly |
| SC-4 | Met | The `model` gate, with SmolLM2-135M-Instruct on each change and Qwen2.5-0.5B-Instruct on `main` and at night |
| SC-5 | Met | The `site` gate passes in Chromium, Firefox and WebKit. The check in Safari by hand is recorded in [#102](https://github.com/AbdelStark/bloodtorch/issues/102) |
| SC-6 | Met | [The published module and snapshots are those of the gates](https://github.com/AbdelStark/bloodtorch/issues/100#issuecomment-8260190200) |

## Deviations from the PRD

Each is a reinterpretation forced by the language or by data, not a reduction in outcome.

| PRD text | Specification | Reason |
|---|---|---|
| Effect rows `/ {Device}`, `/ pure` | `needs { bt.Device }`; no clause | Notation of a different language ([RFC-0001](../rfcs/RFC-0001-language-target-and-toolchain-pin.md)) |
| Multiple dispatch over dtypes and layouts | Closed enums and static traits | Not in the language |
| `nn.Module` as in PyTorch | Trait for parameters; `forward` per type | Trait methods cannot have effects ([RFC-0007](../rfcs/RFC-0007-module-protocol.md)) |
| "greedy token IDs" of `transformers` | Greedy with `repetition_penalty=1.0` stated explicitly | One reference checkpoint enables a penalty by default ([RFC-0012](../rfcs/RFC-0012-generation-sampling-and-cli.md)) |
| Chat template formatting | Built-in formats selected by digest | Avoids an interpreter for untrusted templates ([RFC-0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md)) |
| "quantized/compact" browser model | Compact: 135M parameters in `bf16` | No quantized dtype in scope |
| "mapping" tensor data | Copy by range reads | Works in the browser and needs no borrowed model ([RFC-0009](../rfcs/RFC-0009-checkpoint-loading.md)) |

## Hardest problems

1. **Bit equality with speed.** The contract fixes reduction order before kernels are tuned. If a target cannot reach its budget under NUM-1, the contract changes for all targets.
2. **Tokenizer exactness.** Equality across scripts depends on regex semantics and Unicode versions outside this project's control.
3. **A pre-alpha compiler.** Defects may appear as wrong code. The parity gates are also the project's compiler tests.

## Risk register

| Id | RISK | Resolution |
|---|---|---|
| R-1 | `x86_64` kernels may not equal arm64 in bits; only arm64 and wasm were measured | Closed: the kernel fingerprint is 6378266249168343634 on arm64, x86-64, and wasm32 |
| R-2 | `f32` rotary frequencies may differ from PyTorch in the last bit | Closed: `inv_freq` equals PyTorch for theta 1e5 and 1e6; `cos` and `sin` differ by at most 1.1920929e-7 (2 ULP) at positions 0, 1, 2,000, and 8,191 |
| R-3 | Checkpoint-level tolerances are estimates | Closed: T-HIDDEN is 9.061320702197734e-5 and T-LOGIT is 2.9114570869098632e-5, twice the observed maxima ([RFC-0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md#tolerances)) |
| R-4 | Regex and `std` use different Unicode versions | Closed: the sweep of 310341 assigned Unicode 18.0.0 scalars found no token-id differences ([RFC-0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md#drawbacks)) |
| R-5 | A compiler release breaks or miscompiles the code | Accepted for v0.1: exact pin; upgrades pass all gates alone |
| R-6 | Upstream TLS is unaudited | Accepted for v0.1: downloads are opt-in and digest-checked for reference models ([06](06-security.md)) |

## Open questions

| Id | Question | Owner | Resolved in |
|---|---|---|---|
| OQ-1 | When does the toolchain pin first move? | AbdelStark | Resolved: after v0.1.0 ([RFC-0001](../rfcs/RFC-0001-language-target-and-toolchain-pin.md#open-questions)) |
| OQ-2 | Should a derive replace module delegation code? | AbdelStark | v0.2 planning |
| OQ-3 | Final T-HIDDEN and T-LOGIT budgets | AbdelStark | Resolved: twice the observed maxima ([RFC-0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md#tolerances)) |
| OQ-4 | Can headless WebKit gate the storage path? | AbdelStark | Resolved: yes ([RFC-0015](../rfcs/RFC-0015-wasm-abi-and-playground.md#open-questions)) |
| OQ-5 | Does branch protection apply to the owner? | AbdelStark | Resolved: yes ([RFC-0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md#open-questions)) |
