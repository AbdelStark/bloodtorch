# BloodTorch v0.1 specification

BloodTorch is a tensor and neural-network inference library written in Blood, with an API that follows PyTorch. Version 0.1 loads an unmodified Llama- or Qwen2-family checkpoint from Hugging Face and generates text from a prompt, on a native CPU and in a browser, using the same code.

This document is the entry point to the canonical specification. If code and specification disagree, one of them has a defect, and the fix states which. The [PRD](PRD.md) is the source of intent; where this corpus narrows or reinterprets it, the change is listed under [Deviations](docs/spec/00-overview.md#deviations-from-the-prd).

## Summary of the design

- **Exact kernels.** The order of every floating-point reduction is specified, so optimized, reference, native, and WebAssembly kernels must agree bit for bit. Tolerances apply only between BloodTorch and PyTorch or Lean. ([RFC-0004](docs/rfcs/RFC-0004-numerical-contract-and-kernels.md))
- **Effects in signatures.** Device, autograd, randomness, and model I/O are services that a function must declare and a program root must supply. ([RFC-0005](docs/rfcs/RFC-0005-services-as-effects.md))
- **An unsafe-free core by construction.** The core package has no `ffi` and no host capabilities, so the compiler rejects `std.Unsafe` and direct I/O in it. ([RFC-0002](docs/rfcs/RFC-0002-repository-and-package-boundaries.md))
- **Linear decode state.** The KV cache and scratch buffers must be closed exactly once, and decoding allocates nothing in the steady state. ([RFC-0008](docs/rfcs/RFC-0008-kv-cache-and-buffer-pool.md))
- **A proved model beside tested code.** Lean theorems cover view bounds, broadcasting, and causal masking. Differential tests connect the model to the kernels. ([RFC-0013](docs/rfcs/RFC-0013-lean-spec-and-proofs.md))
- **References that a kernel change cannot edit.** A CI gate separates kernels from the specification and goldens that judge them. ([RFC-0017](docs/rfcs/RFC-0017-ci-gates-isolation-and-site.md))

## Specification

| Document | Content |
|---|---|
| [00 Overview](docs/spec/00-overview.md) | Thesis, users, scope, success criteria, deviations, risks |
| [01 Architecture](docs/spec/01-architecture.md) | Packages, modules, data flow |
| [02 Public API](docs/spec/02-public-api.md) | Supported surface and its stability |
| [03 Data model](docs/spec/03-data-model.md) | Invariants and versioned schemas |
| [04 Error model](docs/spec/04-error-model.md) | Taxonomy, propagation, exit codes |
| [05 Observability](docs/spec/05-observability.md) | Logs, traces, timings, redaction |
| [06 Security](docs/spec/06-security.md) | Threats, trust boundaries, limits |
| [07 Testing strategy](docs/spec/07-testing-strategy.md) | Test layers and required suites |
| [08 Performance budget](docs/spec/08-performance-budget.md) | Targets, their basis, profiling |
| [09 Release and versioning](docs/spec/09-release-and-versioning.md) | Versioning, deprecation, release steps |
| [10 Glossary](docs/spec/10-glossary.md) | Terms |
| [11 Feasibility evidence](docs/spec/11-feasibility-evidence.md) | Measurements and probes behind the claims |

## RFCs

| RFC | Decision | Milestone |
|---|---|---|
| [0001](docs/rfcs/RFC-0001-language-target-and-toolchain-pin.md) | Language target, toolchain pin, notation mapping | v0.1-M1 |
| [0002](docs/rfcs/RFC-0002-repository-and-package-boundaries.md) | Repository layout and the zero-unsafe core | v0.1-M1 |
| [0003](docs/rfcs/RFC-0003-tensor-dtype-and-views.md) | Tensor, dtype, and views | v0.1-M2 |
| [0004](docs/rfcs/RFC-0004-numerical-contract-and-kernels.md) | Numerical contract and kernels | v0.1-M2 |
| [0005](docs/rfcs/RFC-0005-services-as-effects.md) | Services as effects | v0.1-M2 |
| [0006](docs/rfcs/RFC-0006-autograd-tape.md) | Autograd tape | v0.1-M2 |
| [0007](docs/rfcs/RFC-0007-module-protocol.md) | Module protocol and parameter names | v0.1-M2 |
| [0008](docs/rfcs/RFC-0008-kv-cache-and-buffer-pool.md) | KV cache and buffer pool | v0.1-M4 |
| [0009](docs/rfcs/RFC-0009-checkpoint-loading.md) | Checkpoint loading | v0.1-M3 |
| [0010](docs/rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Tokenizer and chat templates | v0.1-M3 |
| [0011](docs/rfcs/RFC-0011-llama-qwen2-architecture.md) | Llama and Qwen2 architecture | v0.1-M4 |
| [0012](docs/rfcs/RFC-0012-generation-sampling-and-cli.md) | Generation, sampling, and CLI | v0.1-M4 |
| [0013](docs/rfcs/RFC-0013-lean-spec-and-proofs.md) | Lean specification and proofs | v0.1-M1 |
| [0014](docs/rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Golden traces and tolerances | v0.1-M2 |
| [0015](docs/rfcs/RFC-0015-wasm-abi-and-playground.md) | WebAssembly ABI and playground | v0.1-M5 |
| [0016](docs/rfcs/RFC-0016-benchmark-harness.md) | Benchmark harness | v0.1-M5 |
| [0017](docs/rfcs/RFC-0017-ci-gates-isolation-and-site.md) | CI gates, isolation, and site | v0.1-M1 |

## Milestones

| Milestone | Exit criterion |
|---|---|
| v0.1-M1 | `lake build` passes with every theorem in RFC-0013 and no `sorry`; workspace and first gates run |
| v0.1-M2 | Operations and gradients match Lean and PyTorch at 1e-5; native and wasm kernels agree in bits |
| v0.1-M3 | Loader accepts both reference checkpoints and rejects the corrupt suite; token ids match exactly |
| v0.1-M4 | `bloodtorch run` reproduces the greedy reference ids for both checkpoints |
| v0.1-M5 | Benchmarks, documentation, and a working browser playground are deployed by CI |

## Changing the specification

A change to a decision amends its RFC in the pull request that needs it, or adds an RFC that supersedes it. The template sections of an RFC are mandatory. Unresolved points are listed as numbered open questions with an owner and a resolution path. Work is tracked in the [implementation tracker](docs/roadmap/IMPLEMENTATION.md).
