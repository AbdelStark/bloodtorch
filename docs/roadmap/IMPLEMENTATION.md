# Implementation Tracker — 2026-12-30

Generated from the spec corpus committed in [PR #1](https://github.com/AbdelStark/bloodtorch/pull/1).
The issues are the source of truth for status. The Status column records the state when this file was last updated.

Priorities: `p0` is on the critical path to a milestone exit, `p1` is needed for v0.1.0, `p2` is the first to defer.
Efforts: `s` is up to one day, `m` is two to four days, `l` is one week or more.

## Milestone: v0.1-M1

Lean specification, workspace, and first gates. 16 issues.

| # | Title | Area | Priority | Effort | RFC | Status |
|---|---|---|---|---|---|---|
| [#2](https://github.com/AbdelStark/bloodtorch/issues/2) | repo: create the workspace, packages, and manifests | core | p0 | m | [0002](../rfcs/RFC-0002-repository-and-package-boundaries.md), [0001](../rfcs/RFC-0001-language-target-and-toolchain-pin.md) | Open |
| [#3](https://github.com/AbdelStark/bloodtorch/issues/3) | core: pin compiler behavior with contract tests | core | p2 | s | [0001](../rfcs/RFC-0001-language-target-and-toolchain-pin.md) | Open |
| [#4](https://github.com/AbdelStark/bloodtorch/issues/4) | ci: add the policy gate for manifests, unsafe code, and dependencies | ci | p0 | m | [0002](../rfcs/RFC-0002-repository-and-package-boundaries.md), [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#5](https://github.com/AbdelStark/bloodtorch/issues/5) | ci: add the core gate on Linux x86-64 and macOS arm64 | ci | p0 | s | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md), [0001](../rfcs/RFC-0001-language-target-and-toolchain-pin.md) | Open |
| [#6](https://github.com/AbdelStark/bloodtorch/issues/6) | ci: enforce change isolation between kernels and their references | ci | p0 | m | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#7](https://github.com/AbdelStark/bloodtorch/issues/7) | docs: add license, security, contributing, and changelog files | docs | p1 | s | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#8](https://github.com/AbdelStark/bloodtorch/issues/8) | fixtures: define JSON schemas for traces, manifests, and tolerances | fixtures | p0 | m | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#9](https://github.com/AbdelStark/bloodtorch/issues/9) | spec: create the Lean project with layout definitions and bounds theorems | spec | p0 | m | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md) | Open |
| [#10](https://github.com/AbdelStark/bloodtorch/issues/10) | spec: prove bounds for narrow and broadcast expansion | spec | p1 | s | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md) | Open |
| [#11](https://github.com/AbdelStark/bloodtorch/issues/11) | spec: define broadcasting and prove associativity and commutativity | spec | p0 | s | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md) | Open |
| [#12](https://github.com/AbdelStark/bloodtorch/issues/12) | spec: define scalar operations and their Float32 instance | spec | p0 | m | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md), [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#13](https://github.com/AbdelStark/bloodtorch/issues/13) | spec: define causal attention and prove the masking theorems | spec | p0 | m | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md), [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#14](https://github.com/AbdelStark/bloodtorch/issues/14) | spec: define the decoder layer and a two-layer model | spec | p0 | m | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md), [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md) | Open |
| [#15](https://github.com/AbdelStark/bloodtorch/issues/15) | spec: emit golden traces from the executable specification | spec | p0 | m | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md), [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#16](https://github.com/AbdelStark/bloodtorch/issues/16) | ci: add the spec gate with an axiom audit | ci | p0 | s | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md), [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#17](https://github.com/AbdelStark/bloodtorch/issues/17) | ci: add the aggregate required job and protect the default branch | ci | p0 | s | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |

## Milestone: v0.1-M2

Tensor, kernels, autograd, and modules. 32 issues.

| # | Title | Area | Priority | Effort | RFC | Status |
|---|---|---|---|---|---|---|
| [#18](https://github.com/AbdelStark/bloodtorch/issues/18) | tensor: implement Layout with checked construction | tensor | p0 | s | [0003](../rfcs/RFC-0003-tensor-dtype-and-views.md) | Open |
| [#19](https://github.com/AbdelStark/bloodtorch/issues/19) | tools: generate operation goldens from pinned PyTorch | fixtures | p0 | m | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#20](https://github.com/AbdelStark/bloodtorch/issues/20) | tensor: implement DType, Storage, and half-precision conversion | tensor | p0 | s | [0003](../rfcs/RFC-0003-tensor-dtype-and-views.md), [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#21](https://github.com/AbdelStark/bloodtorch/issues/21) | autograd: define tape types and gradient table | autograd | p0 | s | [0006](../rfcs/RFC-0006-autograd-tape.md) | Open |
| [#22](https://github.com/AbdelStark/bloodtorch/issues/22) | tensor: implement Tensor, TensorView, AsView, and constructors | tensor | p0 | m | [0003](../rfcs/RFC-0003-tensor-dtype-and-views.md) | Open |
| [#23](https://github.com/AbdelStark/bloodtorch/issues/23) | tensor: implement zero-copy shape operations | tensor | p0 | m | [0003](../rfcs/RFC-0003-tensor-dtype-and-views.md) | Open |
| [#24](https://github.com/AbdelStark/bloodtorch/issues/24) | tensor: implement reshape, contiguous, and cat | tensor | p0 | s | [0003](../rfcs/RFC-0003-tensor-dtype-and-views.md) | Open |
| [#25](https://github.com/AbdelStark/bloodtorch/issues/25) | tensor: implement broadcasting and dtype promotion | tensor | p0 | s | [0003](../rfcs/RFC-0003-tensor-dtype-and-views.md), [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md) | Open |
| [#26](https://github.com/AbdelStark/bloodtorch/issues/26) | ops: implement reference reduction and matrix kernels | ops | p0 | m | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#27](https://github.com/AbdelStark/bloodtorch/issues/27) | ops: implement reference softmax and normalization kernels | ops | p0 | s | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#28](https://github.com/AbdelStark/bloodtorch/issues/28) | ops: implement reference activation and rotary kernels | ops | p0 | s | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#29](https://github.com/AbdelStark/bloodtorch/issues/29) | ops: implement the reference attend kernel | ops | p0 | s | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md), [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md) | Open |
| [#30](https://github.com/AbdelStark/bloodtorch/issues/30) | bench: implement snapshots, statistics, and the matmul benchmark | bench | p0 | m | [0016](../rfcs/RFC-0016-benchmark-harness.md) | Open |
| [#31](https://github.com/AbdelStark/bloodtorch/issues/31) | ops: vectorize and tile dot, linear, and matmul | ops | p0 | l | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#32](https://github.com/AbdelStark/bloodtorch/issues/32) | ops: vectorize normalization, activation, rotary, and attend kernels | ops | p0 | m | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#33](https://github.com/AbdelStark/bloodtorch/issues/33) | core: declare services and their core layers | core | p0 | m | [0005](../rfcs/RFC-0005-services-as-effects.md) | Open |
| [#34](https://github.com/AbdelStark/bloodtorch/issues/34) | bench: implement the parity comparison tool | bench | p0 | m | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#35](https://github.com/AbdelStark/bloodtorch/issues/35) | wasm: build the module and add the wasm gate | wasm | p0 | m | [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md), [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#36](https://github.com/AbdelStark/bloodtorch/issues/36) | ops: gate bit equality across arm64, x86-64, and WebAssembly | ops | p0 | m | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md), [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#37](https://github.com/AbdelStark/bloodtorch/issues/37) | autograd: implement the recording layer and requires_grad | autograd | p0 | s | [0006](../rfcs/RFC-0006-autograd-tape.md), [0005](../rfcs/RFC-0005-services-as-effects.md) | Open |
| [#38](https://github.com/AbdelStark/bloodtorch/issues/38) | nn: implement tensor arithmetic and functional operations | nn | p0 | l | [0007](../rfcs/RFC-0007-module-protocol.md), [0003](../rfcs/RFC-0003-tensor-dtype-and-views.md), [0006](../rfcs/RFC-0006-autograd-tape.md) | Open |
| [#39](https://github.com/AbdelStark/bloodtorch/issues/39) | core: verify effect rows and removal of the tape under NoGrad | core | p2 | s | [0005](../rfcs/RFC-0005-services-as-effects.md) | Open |
| [#40](https://github.com/AbdelStark/bloodtorch/issues/40) | autograd: implement backward for arithmetic, reduction, and shape operations | autograd | p0 | m | [0006](../rfcs/RFC-0006-autograd-tape.md) | Open |
| [#41](https://github.com/AbdelStark/bloodtorch/issues/41) | nn: implement the Module trait, delegation helpers, and Linear | nn | p0 | m | [0007](../rfcs/RFC-0007-module-protocol.md) | Open |
| [#42](https://github.com/AbdelStark/bloodtorch/issues/42) | nn: implement Embedding, RMSNorm, and LayerNorm | nn | p0 | m | [0007](../rfcs/RFC-0007-module-protocol.md) | Open |
| [#43](https://github.com/AbdelStark/bloodtorch/issues/43) | nn: implement scaled_dot_product_attention | nn | p0 | s | [0007](../rfcs/RFC-0007-module-protocol.md), [0006](../rfcs/RFC-0006-autograd-tape.md) | Open |
| [#44](https://github.com/AbdelStark/bloodtorch/issues/44) | autograd: implement backward for softmax, activation, norm, embedding, and rope | autograd | p0 | m | [0006](../rfcs/RFC-0006-autograd-tape.md) | Open |
| [#45](https://github.com/AbdelStark/bloodtorch/issues/45) | autograd: check gradients numerically and against PyTorch | autograd | p0 | m | [0006](../rfcs/RFC-0006-autograd-tape.md), [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#46](https://github.com/AbdelStark/bloodtorch/issues/46) | nn: implement RotaryEmbedding and verify frequencies against PyTorch | nn | p0 | s | [0007](../rfcs/RFC-0007-module-protocol.md), [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md) | Open |
| [#47](https://github.com/AbdelStark/bloodtorch/issues/47) | ci: add the parity gate on both native targets | ci | p0 | s | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md), [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#48](https://github.com/AbdelStark/bloodtorch/issues/48) | core: add stable error codes and message rendering | core | p0 | s | [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md), [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md) | Open |
| [#49](https://github.com/AbdelStark/bloodtorch/issues/49) | ci: run negative fixtures on a schedule | ci | p2 | s | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md), [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |

## Milestone: v0.1-M3

Checkpoint loader and tokenizer. 18 issues.

| # | Title | Area | Priority | Effort | RFC | Status |
|---|---|---|---|---|---|---|
| [#50](https://github.com/AbdelStark/bloodtorch/issues/50) | fixtures: pin reference checkpoints and commit their headers | fixtures | p0 | s | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md), [0009](../rfcs/RFC-0009-checkpoint-loading.md) | Open |
| [#51](https://github.com/AbdelStark/bloodtorch/issues/51) | hub: parse and validate safetensors headers | hub | p0 | m | [0009](../rfcs/RFC-0009-checkpoint-loading.md) | Open |
| [#52](https://github.com/AbdelStark/bloodtorch/issues/52) | hub: resolve single-file and sharded checkpoints | hub | p0 | s | [0009](../rfcs/RFC-0009-checkpoint-loading.md) | Open |
| [#53](https://github.com/AbdelStark/bloodtorch/issues/53) | hub: parse model configuration for Llama and Qwen2 | hub | p0 | m | [0009](../rfcs/RFC-0009-checkpoint-loading.md) | Open |
| [#54](https://github.com/AbdelStark/bloodtorch/issues/54) | hub: load validated tensors into a module | hub | p0 | m | [0009](../rfcs/RFC-0009-checkpoint-loading.md), [0007](../rfcs/RFC-0007-module-protocol.md) | Open |
| [#55](https://github.com/AbdelStark/bloodtorch/issues/55) | hub: compute streaming SHA-256 digests through HubIO | hub | p0 | s | [0009](../rfcs/RFC-0009-checkpoint-loading.md) | Open |
| [#56](https://github.com/AbdelStark/bloodtorch/issues/56) | host: load from directories and the Hugging Face cache | host | p0 | m | [0009](../rfcs/RFC-0009-checkpoint-loading.md), [0005](../rfcs/RFC-0005-services-as-effects.md) | Open |
| [#57](https://github.com/AbdelStark/bloodtorch/issues/57) | host: add opt-in HTTPS download with range requests | host | p2 | l | [0009](../rfcs/RFC-0009-checkpoint-loading.md), [0005](../rfcs/RFC-0005-services-as-effects.md) | Open |
| [#58](https://github.com/AbdelStark/bloodtorch/issues/58) | hub: load the BPE model and implement merging | hub | p0 | m | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Open |
| [#59](https://github.com/AbdelStark/bloodtorch/issues/59) | hub: implement pre-tokenizers | hub | p0 | m | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Open |
| [#60](https://github.com/AbdelStark/bloodtorch/issues/60) | hub: implement NFC normalization | hub | p0 | s | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Open |
| [#61](https://github.com/AbdelStark/bloodtorch/issues/61) | hub: implement added tokens and Tokenizer.encode | hub | p0 | m | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Open |
| [#62](https://github.com/AbdelStark/bloodtorch/issues/62) | hub: implement decoding and the streaming decoder | hub | p0 | s | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Open |
| [#63](https://github.com/AbdelStark/bloodtorch/issues/63) | tools: build the tokenizer suite and its parity command | fixtures | p0 | m | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md), [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#64](https://github.com/AbdelStark/bloodtorch/issues/64) | hub: implement ChatML formats selected by template digest | hub | p0 | s | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Open |
| [#65](https://github.com/AbdelStark/bloodtorch/issues/65) | hub: reach exact tokenizer parity and gate it | hub | p0 | s | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md), [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#66](https://github.com/AbdelStark/bloodtorch/issues/66) | hub: sweep all code points for Unicode version differences | hub | p1 | s | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Open |
| [#67](https://github.com/AbdelStark/bloodtorch/issues/67) | hub: fuzz checkpoint and tokenizer parsers | hub | p1 | m | [0009](../rfcs/RFC-0009-checkpoint-loading.md), [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | Open |

## Milestone: v0.1-M4

Model, generation, and command line. 16 issues.

| # | Title | Area | Priority | Effort | RFC | Status |
|---|---|---|---|---|---|---|
| [#68](https://github.com/AbdelStark/bloodtorch/issues/68) | tensor: implement the linear KvCache | tensor | p0 | m | [0008](../rfcs/RFC-0008-kv-cache-and-buffer-pool.md) | Open |
| [#69](https://github.com/AbdelStark/bloodtorch/issues/69) | tensor: implement the linear BufferPool | tensor | p0 | s | [0008](../rfcs/RFC-0008-kv-cache-and-buffer-pool.md) | Open |
| [#70](https://github.com/AbdelStark/bloodtorch/issues/70) | test: add compile-fail fixtures for ownership and effects | core | p1 | s | [0008](../rfcs/RFC-0008-kv-cache-and-buffer-pool.md), [0005](../rfcs/RFC-0005-services-as-effects.md) | Open |
| [#71](https://github.com/AbdelStark/bloodtorch/issues/71) | models: define the Llama structure and parameter names | models | p0 | m | [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md), [0007](../rfcs/RFC-0007-module-protocol.md) | Open |
| [#72](https://github.com/AbdelStark/bloodtorch/issues/72) | tools: generate tiny-model goldens | fixtures | p0 | s | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md), [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md) | Open |
| [#73](https://github.com/AbdelStark/bloodtorch/issues/73) | models: implement full-sequence forward with probe points | models | p0 | m | [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md) | Open |
| [#74](https://github.com/AbdelStark/bloodtorch/issues/74) | models: implement cached step and prefill | models | p0 | l | [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md), [0008](../rfcs/RFC-0008-kv-cache-and-buffer-pool.md) | Open |
| [#75](https://github.com/AbdelStark/bloodtorch/issues/75) | models: implement greedy and top-p selection | models | p0 | s | [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md) | Open |
| [#76](https://github.com/AbdelStark/bloodtorch/issues/76) | models: implement the generation session | models | p0 | m | [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md) | Open |
| [#77](https://github.com/AbdelStark/bloodtorch/issues/77) | host: implement the live random layer | host | p0 | s | [0005](../rfcs/RFC-0005-services-as-effects.md) | Open |
| [#78](https://github.com/AbdelStark/bloodtorch/issues/78) | cli: implement bloodtorch run | cli | p0 | m | [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md) | Open |
| [#79](https://github.com/AbdelStark/bloodtorch/issues/79) | cli: add statistics, JSON events, and trace output | cli | p1 | m | [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md), [0005](../rfcs/RFC-0005-services-as-effects.md), [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#80](https://github.com/AbdelStark/bloodtorch/issues/80) | tools: generate checkpoint goldens and greedy references | fixtures | p0 | m | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md), [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md) | Open |
| [#81](https://github.com/AbdelStark/bloodtorch/issues/81) | models: verify checkpoint parity and calibrate tolerances | models | p0 | m | [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md), [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#82](https://github.com/AbdelStark/bloodtorch/issues/82) | ci: add the model gate | ci | p1 | s | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md), [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | Open |
| [#83](https://github.com/AbdelStark/bloodtorch/issues/83) | docs: write the README and quick start | docs | p1 | s | [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md) | Open |

## Milestone: v0.1-M5

Benchmarks, playground, site, and release. 19 issues.

| # | Title | Area | Priority | Effort | RFC | Status |
|---|---|---|---|---|---|---|
| [#84](https://github.com/AbdelStark/bloodtorch/issues/84) | wasm: implement the model ABI | wasm | p0 | l | [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md) | Open |
| [#85](https://github.com/AbdelStark/bloodtorch/issues/85) | site: implement the inference worker | site | p0 | m | [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md) | Open |
| [#86](https://github.com/AbdelStark/bloodtorch/issues/86) | site: implement model download, storage, and local files | site | p0 | m | [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md), [0009](../rfcs/RFC-0009-checkpoint-loading.md) | Open |
| [#87](https://github.com/AbdelStark/bloodtorch/issues/87) | site: create the build and landing page | site | p0 | m | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#88](https://github.com/AbdelStark/bloodtorch/issues/88) | site: build the playground page | site | p0 | m | [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md) | Open |
| [#89](https://github.com/AbdelStark/bloodtorch/issues/89) | site: test the playground in three browser engines | site | p1 | m | [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md), [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#90](https://github.com/AbdelStark/bloodtorch/issues/90) | bench: add prefill, decode, and memory benchmarks | bench | p0 | m | [0016](../rfcs/RFC-0016-benchmark-harness.md) | Open |
| [#91](https://github.com/AbdelStark/bloodtorch/issues/91) | bench: measure WebAssembly speed, memory, and bundle size | bench | p1 | m | [0016](../rfcs/RFC-0016-benchmark-harness.md), [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md) | Open |
| [#92](https://github.com/AbdelStark/bloodtorch/issues/92) | ci: publish snapshots and gate bundle size and memory | ci | p1 | s | [0016](../rfcs/RFC-0016-benchmark-harness.md), [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#93](https://github.com/AbdelStark/bloodtorch/issues/93) | ops: fuse the SwiGLU and normalization loops | ops | p2 | m | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md), [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md) | Open |
| [#94](https://github.com/AbdelStark/bloodtorch/issues/94) | models: process prompts in blocks | models | p1 | l | [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md), [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#95](https://github.com/AbdelStark/bloodtorch/issues/95) | bench: verify the performance budget on the reference machine | bench | p1 | m | [0016](../rfcs/RFC-0016-benchmark-harness.md), [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | Open |
| [#96](https://github.com/AbdelStark/bloodtorch/issues/96) | docs: write the PyTorch migration guide with checked snippets | docs | p0 | m | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md), [0007](../rfcs/RFC-0007-module-protocol.md) | Open |
| [#97](https://github.com/AbdelStark/bloodtorch/issues/97) | docs: write developer guides for services, loading, and Lean parity | docs | p1 | m | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md), [0005](../rfcs/RFC-0005-services-as-effects.md) | Open |
| [#98](https://github.com/AbdelStark/bloodtorch/issues/98) | site: generate the API reference | site | p1 | s | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#99](https://github.com/AbdelStark/bloodtorch/issues/99) | site: render the benchmark page from snapshots | site | p1 | s | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md), [0016](../rfcs/RFC-0016-benchmark-harness.md) | Open |
| [#100](https://github.com/AbdelStark/bloodtorch/issues/100) | ci: deploy the site after all gates pass | ci | p0 | m | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |
| [#101](https://github.com/AbdelStark/bloodtorch/issues/101) | ci: build and attest release artifacts | ci | p1 | m | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md), [0001](../rfcs/RFC-0001-language-target-and-toolchain-pin.md) | Open |
| [#102](https://github.com/AbdelStark/bloodtorch/issues/102) | release: complete the v0.1.0 checklist | docs | p0 | s | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | Open |

## Tracking Issues

| # | Subsystem | RFC | Issues | Closes in |
|---|---|---|---|---|
| [#103](https://github.com/AbdelStark/bloodtorch/issues/103) | Toolchain and repository | [0001](../rfcs/RFC-0001-language-target-and-toolchain-pin.md), [0002](../rfcs/RFC-0002-repository-and-package-boundaries.md) | 3 | v0.1-M1 |
| [#104](https://github.com/AbdelStark/bloodtorch/issues/104) | Tensor, dtype, and views | [0003](../rfcs/RFC-0003-tensor-dtype-and-views.md) | 6 | v0.1-M2 |
| [#105](https://github.com/AbdelStark/bloodtorch/issues/105) | Numerical kernels | [0004](../rfcs/RFC-0004-numerical-contract-and-kernels.md) | 8 | v0.1-M5 |
| [#106](https://github.com/AbdelStark/bloodtorch/issues/106) | Services as effects | [0005](../rfcs/RFC-0005-services-as-effects.md) | 3 | v0.1-M4 |
| [#107](https://github.com/AbdelStark/bloodtorch/issues/107) | Autograd tape | [0006](../rfcs/RFC-0006-autograd-tape.md) | 5 | v0.1-M2 |
| [#108](https://github.com/AbdelStark/bloodtorch/issues/108) | Modules and functional API | [0007](../rfcs/RFC-0007-module-protocol.md) | 5 | v0.1-M2 |
| [#109](https://github.com/AbdelStark/bloodtorch/issues/109) | KV cache and buffer pool | [0008](../rfcs/RFC-0008-kv-cache-and-buffer-pool.md) | 3 | v0.1-M4 |
| [#110](https://github.com/AbdelStark/bloodtorch/issues/110) | Checkpoint loading | [0009](../rfcs/RFC-0009-checkpoint-loading.md) | 8 | v0.1-M3 |
| [#111](https://github.com/AbdelStark/bloodtorch/issues/111) | Tokenizer and chat formats | [0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md) | 9 | v0.1-M3 |
| [#112](https://github.com/AbdelStark/bloodtorch/issues/112) | Llama and Qwen2 architecture | [0011](../rfcs/RFC-0011-llama-qwen2-architecture.md) | 5 | v0.1-M5 |
| [#113](https://github.com/AbdelStark/bloodtorch/issues/113) | Generation and command line | [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md) | 6 | v0.1-M4 |
| [#114](https://github.com/AbdelStark/bloodtorch/issues/114) | Lean specification and proofs | [0013](../rfcs/RFC-0013-lean-spec-and-proofs.md) | 8 | v0.1-M1 |
| [#115](https://github.com/AbdelStark/bloodtorch/issues/115) | Golden traces and differential tests | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) | 7 | v0.1-M4 |
| [#116](https://github.com/AbdelStark/bloodtorch/issues/116) | WebAssembly module and playground | [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md) | 6 | v0.1-M5 |
| [#117](https://github.com/AbdelStark/bloodtorch/issues/117) | Benchmark harness | [0016](../rfcs/RFC-0016-benchmark-harness.md) | 5 | v0.1-M5 |
| [#118](https://github.com/AbdelStark/bloodtorch/issues/118) | CI gates, isolation, and site | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md) | 14 | v0.1-M5 |

## Cross-Cutting Dependencies

These are the dependencies that cross a subsystem boundary and shape the schedule. Each issue lists all of its own.

- [#2](https://github.com/AbdelStark/bloodtorch/issues/2) blocks [#5](https://github.com/AbdelStark/bloodtorch/issues/5) because the gate runs the test suites of the workspace packages.
- [#8](https://github.com/AbdelStark/bloodtorch/issues/8) blocks [#15](https://github.com/AbdelStark/bloodtorch/issues/15) because emitted traces must validate against the published format.
- [#15](https://github.com/AbdelStark/bloodtorch/issues/15) blocks [#19](https://github.com/AbdelStark/bloodtorch/issues/19) because PyTorch goldens are cross-checked against the Lean traces.
- [#11](https://github.com/AbdelStark/bloodtorch/issues/11) blocks [#25](https://github.com/AbdelStark/bloodtorch/issues/25) because the shape test table comes from the Lean definition.
- [#19](https://github.com/AbdelStark/bloodtorch/issues/19) blocks [#38](https://github.com/AbdelStark/bloodtorch/issues/38) because operations are accepted on parity with PyTorch.
- [#26](https://github.com/AbdelStark/bloodtorch/issues/26) blocks [#31](https://github.com/AbdelStark/bloodtorch/issues/31) because the optimized kernel must equal the reference in bits.
- [#6](https://github.com/AbdelStark/bloodtorch/issues/6) blocks [#31](https://github.com/AbdelStark/bloodtorch/issues/31) because kernels may be optimized only after their expected values are locked.
- [#30](https://github.com/AbdelStark/bloodtorch/issues/30) blocks [#31](https://github.com/AbdelStark/bloodtorch/issues/31) because performance changes need a before and after snapshot.
- [#35](https://github.com/AbdelStark/bloodtorch/issues/35) blocks [#36](https://github.com/AbdelStark/bloodtorch/issues/36) because bit equality is compared across native and WebAssembly builds.
- [#21](https://github.com/AbdelStark/bloodtorch/issues/21) blocks [#22](https://github.com/AbdelStark/bloodtorch/issues/22) because a tensor carries the tape node id.
- [#38](https://github.com/AbdelStark/bloodtorch/issues/38) blocks [#41](https://github.com/AbdelStark/bloodtorch/issues/41) because layers call the functional operations.
- [#41](https://github.com/AbdelStark/bloodtorch/issues/41) blocks [#54](https://github.com/AbdelStark/bloodtorch/issues/54) because loading fills parameters through the module protocol.
- [#50](https://github.com/AbdelStark/bloodtorch/issues/50) blocks [#51](https://github.com/AbdelStark/bloodtorch/issues/51) because header tests use the pinned checkpoint headers.
- [#35](https://github.com/AbdelStark/bloodtorch/issues/35) blocks [#65](https://github.com/AbdelStark/bloodtorch/issues/65) because tokenizer parity is also checked in Node.
- [#31](https://github.com/AbdelStark/bloodtorch/issues/31) blocks [#74](https://github.com/AbdelStark/bloodtorch/issues/74) because cached inference uses the optimized kernels.
- [#54](https://github.com/AbdelStark/bloodtorch/issues/54) blocks [#71](https://github.com/AbdelStark/bloodtorch/issues/71) because the model constructor loads through the validated path.
- [#63](https://github.com/AbdelStark/bloodtorch/issues/63) blocks [#80](https://github.com/AbdelStark/bloodtorch/issues/80) because model prompts are encoded by the pinned tokenizer.
- [#81](https://github.com/AbdelStark/bloodtorch/issues/81) blocks [#90](https://github.com/AbdelStark/bloodtorch/issues/90) because speed is reported only for a model with correct output.
- [#76](https://github.com/AbdelStark/bloodtorch/issues/76) blocks [#84](https://github.com/AbdelStark/bloodtorch/issues/84) because the browser uses the same generation session as the command line.
- [#55](https://github.com/AbdelStark/bloodtorch/issues/55) blocks [#86](https://github.com/AbdelStark/bloodtorch/issues/86) because browser downloads are verified before use.
- [#16](https://github.com/AbdelStark/bloodtorch/issues/16) blocks [#87](https://github.com/AbdelStark/bloodtorch/issues/87) because the site publishes the proof status produced by the gate.
- [#82](https://github.com/AbdelStark/bloodtorch/issues/82) blocks [#100](https://github.com/AbdelStark/bloodtorch/issues/100) because publication requires every correctness gate.

Longest dependency chain, weighted by effort: [#9](https://github.com/AbdelStark/bloodtorch/issues/9), [#12](https://github.com/AbdelStark/bloodtorch/issues/12), [#13](https://github.com/AbdelStark/bloodtorch/issues/13), [#14](https://github.com/AbdelStark/bloodtorch/issues/14), [#15](https://github.com/AbdelStark/bloodtorch/issues/15), [#19](https://github.com/AbdelStark/bloodtorch/issues/19), [#20](https://github.com/AbdelStark/bloodtorch/issues/20), [#22](https://github.com/AbdelStark/bloodtorch/issues/22), [#23](https://github.com/AbdelStark/bloodtorch/issues/23), [#25](https://github.com/AbdelStark/bloodtorch/issues/25), [#38](https://github.com/AbdelStark/bloodtorch/issues/38), [#41](https://github.com/AbdelStark/bloodtorch/issues/41), [#48](https://github.com/AbdelStark/bloodtorch/issues/48), [#51](https://github.com/AbdelStark/bloodtorch/issues/51), [#52](https://github.com/AbdelStark/bloodtorch/issues/52), [#54](https://github.com/AbdelStark/bloodtorch/issues/54), [#71](https://github.com/AbdelStark/bloodtorch/issues/71), [#73](https://github.com/AbdelStark/bloodtorch/issues/73), [#74](https://github.com/AbdelStark/bloodtorch/issues/74), [#76](https://github.com/AbdelStark/bloodtorch/issues/76), [#84](https://github.com/AbdelStark/bloodtorch/issues/84), [#85](https://github.com/AbdelStark/bloodtorch/issues/85), [#86](https://github.com/AbdelStark/bloodtorch/issues/86), [#88](https://github.com/AbdelStark/bloodtorch/issues/88), [#89](https://github.com/AbdelStark/bloodtorch/issues/89), [#100](https://github.com/AbdelStark/bloodtorch/issues/100), [#102](https://github.com/AbdelStark/bloodtorch/issues/102).
