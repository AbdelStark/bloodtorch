# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [docs/spec/09-release-and-versioning.md](docs/spec/09-release-and-versioning.md). Changes to the bits a kernel produces are listed under "Numerics".

## [Unreleased]

## [0.1.0] - 2026-12-31

The first release. It generates text from SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct on the command line, and from SmolLM2 in a browser. Any interface can change in 0.2.

### Known limits

- The kernels are tested against PyTorch and a Lean model, on the inputs in `fixtures/`. The theorems are about the Lean model, not about the kernels.
- The TLS implementation behind `--download` is not audited. The files of the two checkpoints are checked against recorded digests, other files are not (R-6).
- The compiler is young. The version is pinned to Blood 0.0.28, and another version can break or miscompile the code (R-5).
- One CPU thread, one prompt at a time, no quantization. Other checkpoints of the same architectures may load, and none is tested.
- The macOS binary needs macOS 15 on Apple Silicon and is not notarized.

### Changed

- The library package is called `bt`, like its namespace, and no longer `bloodtorch`. Blood refuses a fetched package that declares names outside its own, so the library could not be used from another repository. A manifest that depends on it now says `Dep { name: "bt" }`.
- T-HIDDEN is 9.061320702197734e-5 and T-LOGIT is 2.9114570869098632e-5, twice the observed checkpoint maxima.
- `Llama.prefill` runs blocks of 32 positions, and `KvCache.write` accepts a block. The logits keep their bits. On an Apple M4 Max with SmolLM2-135M-Instruct, prefill of 128 tokens went from 68 to 111 tokens per second.
- R-4 closed: the Unicode 18.0.0 code-point sweep found no tokenizer id differences.

### Removed

- `TensorError.DTypeMismatch` and its code `tensor.dtype_mismatch`. No operation raised it: operations promote or convert.

### Fixed

- `bloodtorch run` exits with code 0 when the reader of its output closes the pipe. The signal ended it with code 141.
- Probe spans contain the work that they name, and `layers.{i}` contains its parts. The times per layer in the playground were close to 0, and missing for models with many layers.

### Added

- Release archives for macOS arm64 and Linux x86-64 with build provenance, `bloodtorch.wasm`, snapshots and `SHA256SUMS`, built and tested from a tag.
- `bloodtorch-bench` measures `load` and `encode`, also in WebAssembly, and `matmul` in WebAssembly through the export `bt_run_linear`. The schema `bench.v1` has the two new names. `decode` no longer counts the last call, which only selects a token.
- `bloodtorch run --download` and `--revision` fetch a model from the Hugging Face hub, resume, and check pinned digests. `LoadError.DigestMismatch` with code `load.digest_mismatch`.
- `bloodtorch run --stats`, `--json` and `--trace`, `BLOODTORCH_LOG=debug`, and the JSON schema `events.v1`.
- Mutation fuzzing of the header, index, configuration, and tokenizer JSON parsers, with a scheduled CI run.
- Migration guide from PyTorch, with snippet pairs checked by `tools/snippets.py`.
- Site gate that runs the playground in headless Chromium, Firefox, and WebKit.
- OQ-4 resolved: headless WebKit gates the playground storage path.
- Website with a landing page, a live attention mask and guides, published from `main`.
- Blood workspace with packages `bt`, `bloodtorch_host`, `bloodtorch_wasm`, `bloodtorch_cli`, and `bloodtorch_bench`, pinned to Blood 0.0.28.
- JSON schemas `trace.v1`, `fixtures.v1`, `tolerances.v1`, `models.v1`, `tokenizer.v1`, `tokenizer-codepoints.v1`, and `llm.v1`.
- `bt.nn.Module`, `ParamSpec`, `ParamError`, `child_parameters`, `strip_field`, and `Linear`.
- Stable error codes, message rendering, and `docs/error-codes.md`.
- Pinned reference checkpoints, committed safetensors headers, and `fixtures/models.json`.
- Safetensors header parsing and validation for ST-1 to ST-7.
- Single-file and sharded checkpoint resolution, including ST-9 path checks.
- `bt.hub.load_into` with ST-8 matching, tied names, and half-precision storage.
- `bt.hub.parse_config` for Llama and Qwen2 `config.json` and `generation_config.json`.
- `bt.nn.Embedding`, `bt.nn.RMSNorm`, and `bt.nn.LayerNorm`.
- `bt.nn.RotaryEmbedding` with split-half frequencies.
- `bt.KvShape`, `bt.KvCache`, and `bt.CacheError`.
- `bt.BufferPool` and `bt.Scratch`.
- `bt.models.llama` structure, parameter names, `Llama.new`, and `Llama.load`.
- WebAssembly build of the operation harness, Node parity, and the `wasm` CI gate.
- Native `parity` CI gate on Linux x86-64 and macOS arm64.
- Kernel fingerprint compared across arm64, x86-64, and WebAssembly.
- `bt.backward` for arithmetic, reductions, and shape operations.
- `bt.backward` for softmax, activations, norms, embedding, and rotary embedding.
- `bt.nn.functional.scaled_dot_product_attention` with a fused inference path and a composed recording path.
- PyTorch gradient goldens, `bloodtorch-parity grads`, and a 50-step SGD smoke test.
- PyTorch tiny-model goldens covering bias, tying, and one or two KV heads.
- `Llama.forward` for Llama and Qwen2, with RFC-0011 probe points, and `bloodtorch-parity llm`.
- `Llama.step` and `Llama.prefill` for cached decode with `KvCache` and `BufferPool`.
- `bt.models.Sampling`, `argmax`, and `sample_top_p` for greedy and nucleus selection.
- `bt.models.Session` for pull-based generation with EOS, token-limit, and context-full stops.
- `bt.hub.sha256` for streaming SHA-256 of a `HubIO` file.
- `bt.host.HubDir` and `bt.host.resolve_model` for local directories and the Hugging Face cache.
- `bt.hub.BpeModel` for byte-level BPE vocabulary, both merge formats, and heap merging.
- `bt.hub.PreTokenizer` for Digits, Isolated Split, and the GPT-2 byte-level pattern.
- `bt.hub.nfc` for Unicode NFC normalization.
- `bt.hub.Tokenizer` for `tokenizer.json`, added tokens, `encode`, `decode`, `token_to_id`, and `StreamDecoder`.
- Tokenizer suite goldens for SmolLM2 and Qwen2.5, and `bloodtorch-parity tokenizer`.
- Code-point sweep of assigned Unicode 18.0.0 scalars, `bloodtorch-parity tokenizer --case codepoints`.
- `bt.hub.ChatFormat` for SmolLM2 and Qwen2.5 ChatML, selected by template digest.
- Exact tokenizer parity in the native `parity` gate and in the Node `wasm` gate.
- Checkpoint greedy ids, admission gaps, and hidden-state goldens for SmolLM2 and Qwen2.5.
- `bt.host.RngLive` draws one system seed, reports it, and then follows `bt.Rng.Replay`.
- Checkpoint hidden states, logits, and greedy ids compared by `bloodtorch-parity llm`.
- `model` CI gate: SmolLM2 checkpoint parity on every pull request, and Qwen2.5 on `main` and nightly.
- `bloodtorch run` loads a local checkpoint, encodes a prompt, and streams generated text.
- WebAssembly model ABI of RFC-0015: load through host imports, pull generated text, and read `timings.v1`.
- Site build renders Markdown with the first-party `md` package. The landing page shows generated proof and benchmark claims, each with its commit.
- Inference worker for the RFC-0015 protocol: load local files, generate, stop between tokens, and replace the instance after a trap.
- Browser download of the pinned SmolLM2 checkpoint into origin private storage, with resume, SHA-256 checks, local files, and cache clearing.
- Browser playground that downloads or opens local SmolLM2 files, streams generated text, and shows the seed and per-layer timings.
- `bloodtorch-bench` measures SmolLM2 prefill, decode, and memory under RFC-0016, and rejects a decode whose ids differ from the golden.
- `node bench/wasm/run.mjs` measures the same prefill, decode, and memory protocol in WebAssembly, records `bloodtorch.wasm` raw and gzip sizes, and rejects a decode whose text differs from native.
- `bench` CI gate publishes one snapshot per target, warns on a timing regression, and fails on a malformed snapshot or a missed PB-7, PB-8, or PB-9 limit.
- `Llama.load` keeps one-element `bf16` placeholders until each checkpoint tensor replaces them, so load does not hold two copies of a weight.

### Numerics

- `Llama.forward` keeps `f32` activations when checkpoint weights are `bf16`.
