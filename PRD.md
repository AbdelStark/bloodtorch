PRD: BloodTorch — PyTorch-Ergonomic Tensor & Inference Library in Blood (v0.1)


Status: Draft (v0.1 MVP)
Language: Blood (pure Blood core, zero std.Unsafe in math/autograd/model code) + Lean 4 (executable op & shape-semantics spec)
Targets: Native host (CPU) and freestanding wasm32-unknown-unknown (including browser runtime)

1. Problem & Goal

Porting PyTorch models into a new systems language is usually painful because APIs rename familiar modules, tensor shape or dtype mismatches only blow up deep inside a forward pass, and silent numeric drift sneaks in during kernel optimizations.
Goal: Build bloodtorch, a tensor and neural-network library in Blood that mirrors PyTorch's naming, module composition, and idioms (Tensor, nn.Module, nn.Linear, nn.RMSNorm, nn.Embedding, functional, no_grad) so Python/PyTorch developers can switch with minimal friction. Pair it with Blood's native strengths—algebraic effects for device/RNG/autograd/checkpoint I/O, linear ownership for KV caches and scratch buffers, and multiple dispatch over dtypes and layouts—plus a Lean 4 reference spec in spec/. The v0.1 MVP loads real open-weights model files directly from Hugging Face (config.json, tokenizer.json, and *.safetensors) and runs end-to-end greedy and sampled text generation on an actual user prompt. Because Blood is pre-alpha, v0.1 targets PyTorch API familiarity, exact numerical parity, and clean single-node inference, not distributed training.

2. Scope


In Scope (v0.1 MVP)

• PyTorch-familiar tensor & module API: Familiar constructors and ops (zeros, ones, arange, cat, reshape, transpose, permute, matmul, softmax, silu, gelu, rope, scaled_dot_product_attention) across f32, f16, and bf16 (with f32 accumulation), plus nn.Module layers (Linear, Embedding, RMSNorm, LayerNorm, RotaryEmbedding) and a side-by-side PyTorch-to-BloodTorch migration guide.
• Hugging Face model loading (hub & safetensors): Zero-Python loader for local or downloaded Hugging Face model directories reading config.json, model.safetensors (including sharded model.safetensors.index.json), and tokenizer.json (BPE / byte-level BPE pre-tokenization, encode, decode, chat template formatting, and EOS handling).
• End-to-end reference LLM architecture (models.llama): Complete decoder-only Transformer forward pass supporting Llama / Qwen2-style configs (grouped-query attention, RoPE, SwiGLU MLP, RMSNorm, optional tied word embeddings) verified against a small open-weights Hugging Face checkpoint (e.g., SmolLM2-135M-Instruct or Qwen2.5-0.5B-Instruct) on real prompts.
• Effect-based execution (Device, Autograd, Rng, HubIO):
	• Device effect selecting CPU execution (CpuHost) or WebAssembly (WasmHost) without rewriting model code.
	• Autograd effect recording reverse-mode tapes for core tensor ops (backward tested on small layers) while no_grad installs a zero-overhead no-tape handler for inference.
	• Rng effect providing deterministic seed replay (RngReplay) for greedy/sampled decoding parity tests and live entropy (RngLive) for temperature/top-p sampling.
	• HubIO effect abstracting filesystem/HTTP range reads for safetensors and tokenizer files.
• Linear buffer & KV-cache lifecycle (BufferPool): Linear ownership for preallocated KV-cache pages and scratchpad activation arenas so token-by-token decoding reuses memory deterministically without leaking or aliasing in-place buffers.
• Lean 4 formal spec & agentic guardrails (spec/): Executable Lean 4 models of broadcasting, stride/view indexing, softmax, RMSNorm, RoPE, and causal attention masking; proved shape/index bounds and causal-mask invariants with zero sorry; intermediate layer-trace emission; and differential comparison against PyTorch and Blood.
• Performance benchmarks (bench/): Reproducible prefill throughput (tokens/sec), decode latency (ms/token, median & p95), peak RSS / KV-cache memory, matmul GFLOP/s, and gzipped bloodtorch.wasm bundle size, exported as versioned JSON snapshots.
• Landing page, dev docs & live browser playground (site/): Static site built and deployed to GitHub Pages via CI containing:
	• A landing page highlighting PyTorch-to-BloodTorch side-by-side snippets, supported Hugging Face architectures, proof status, and latest CI benchmark numbers.
	• Developer docs covering installation, PyTorch migration cheat sheet, nn.Module authoring, effect handlers (Device, Autograd, Rng, HubIO), safetensors loading, and Lean 4 spec parity.
	• An interactive browser playground executing compiled bloodtorch.wasm inside a Web Worker that loads a quantized/compact open-weights Hugging Face model (cached in browser storage or picked from local disk) and runs live prompt generation with temperature/top-p controls and per-layer timing readouts.

Out of Scope (v0.1)

• Multi-GPU / distributed training, custom CUDA/Metal/Vulkan kernels, and optimizer suites beyond basic SGD smoke tests for Autograd.
• Automatic torch.fx / TorchScript graph compilation or arbitrary Python code execution (trust_remote_code).
• Multimodal (vision/audio) model architectures — deferred to v0.2.
• In-browser compilation of user-edited Blood code (the v0.1 playground runs precompiled bloodtorch.wasm).

3. Functional Requirements

1. PyTorch API ergonomics: Public tensor ops, nn layer names, parameter keys (model.layers.{i}.self_attn.q_proj.weight, etc.), and reduction semantics (dim, keepdim) must match PyTorch conventions so Hugging Face safetensors weights map directly with zero offline weight renaming.
2. End-to-end Hugging Face prompt inference: Given a valid open-weights Llama/Qwen2-style Hugging Face repo directory (or cached files), the CLI (bloodtorch run <model> --prompt "...") must tokenize the prompt, run prefill and KV-cached autoregressive decoding, and stream decoded text matching Hugging Face transformers greedy token IDs.
3. Effect purity: Core tensor, nn, and tokenizer routines must declare their exact effects (/ {Device}, / {Autograd}, / {Rng}, / {HubIO}, or / pure); no hidden global device state, implicit tape mutation, or ambient RNG is allowed.
4. Safe KV-cache & scratch ownership: Mutable KV-cache slots and in-place scratch tensors must be tracked linearly across decode steps so stale slices cannot be aliased or read past seq_len.
5. Strict safetensors validation: The loader must verify header bounds, tensor byte offsets, dtypes, and expected parameter shapes before mapping any tensor data, reporting mismatches through an explicit LoadError effect.
6. Zero-unsafe core: Tensor math, nn layers, tokenizer, and safetensors parsing must compile without std.Unsafe; only thin OS/host adapters for file mapping or CLI I/O may live outside the pure core.
7. Lean 4 proof & numerical parity: spec/ must build cleanly via lake build with zero sorry placeholders and prove:
	• Strided view indexing (reshape, transpose, permute) stays strictly within backing buffer bounds for all valid shapes.
	• Causal attention masking assigns zero probability weight to every future position j > i.
	• Broadcasting rules are associative and match NumPy/PyTorch output shape derivation.
8. Agentic change isolation: spec/ is locked read-only during Blood kernel optimization passes (tiling, SIMD-friendly loops, KV-cache reuse); every Blood change must stay within documented tolerance against both Lean 4 traces (atol <= 1e-5 on f32) and PyTorch golden logits.
9. Reproducible benchmarks & CI Pages deployment: bench/ must emit versioned JSON with fixed prompt lengths, warmup steps, and iteration counts; GitHub Actions must build and publish site/ to GitHub Pages only after proof, parity, and wasm32-unknown-unknown build gates pass.

4. Module Layout

• spec/ — Lean 4 executable tensor/shape/attention spec, invariant proofs, and golden trace emitter.
• tensor — Dense & strided Tensor, dtype promotion (f32, f16, bf16), broadcasting, and linear BufferPool arenas.
• ops — CPU and Wasm compute kernels (matmul, softmax, rmsnorm, layernorm, silu, gelu, rope, causal GQA attention).
• autograd — Autograd effect, reverse-mode tape handler, no_grad handler, and backward rules for core ops.
• nn — PyTorch-mirrored Module interface, Linear, Embedding, RMSNorm, LayerNorm, and RotaryEmbedding.
• hub — HubIO effect, safetensors parser/validator (single & sharded), config.json loader, and tokenizer.json BPE engine.
• models — Decoder-only Transformer (llama / qwen2 compatible), KV-cache decode loop, and greedy/temperature/top-p sampler (Rng effect).
• cli — bloodtorch run binary for prompt inference on local or downloaded Hugging Face checkpoints.
• bench — Native and wasm32-unknown-unknown prefill/decode/memory benchmark harness and JSON reporter.
• site — GitHub Pages landing page, PyTorch migration guide, API docs, benchmark charts, and Web Worker playground running bloodtorch.wasm.

5. Acceptance Criteria & Milestones

1. M1 — Lean 4 Spec & Proofs: spec/ builds under lake build with zero sorry, proves strided bounds safety, broadcasting rules, and causal attention masking, and emits layer-level golden traces.
2. M2 — Tensor, Ops & Autograd Parity: tensor, ops, and autograd pass unit tests, numerical gradient checks, and Lean/PyTorch trace parity (atol <= 1e-5 for f32) on native and wasm32-unknown-unknown.
3. M3 — Hugging Face Loader & Tokenizer: hub parses single and sharded safetensors files plus config.json and tokenizer.json, matching Hugging Face tokenizers token IDs 100% on a multilingual and code prompt suite.
4. M4 — Real Open-Weights Prompt Inference: bloodtorch run loads an unmodified open-weights Hugging Face checkpoint (e.g., SmolLM2-135M-Instruct or Qwen2.5-0.5B-Instruct) and reproduces Hugging Face transformers greedy output tokens on real prompts.
5. M5 — Benchmarks, Docs & GitHub Pages Playground: bench/ publishes reproducible prefill/decode/memory JSON metrics, and CI deploys site/ to GitHub Pages with the PyTorch-to-BloodTorch guide, API docs, and working browser prompt inference via bloodtorch.wasm.

6. Key Risks & Mitigations

• Pre-alpha compiler throughput on matmul: Pure scalar loops over hundreds of millions of parameters can make prompt prefill slow. Mitigation: Cache-tile matmul and fuse RMSNorm / RoPE / SwiGLU inside ops, gating every optimization against Lean 4 and PyTorch reference traces, and validate v0.1 first against a compact open-weights model (135M–500M parameters).
• Browser memory limits for model weights: Full f32 weights can exceed comfortable browser tab RAM. Mitigation: Support direct f16/bf16 storage in safetensors without eager full-model f32 expansion, stream shards inside the Web Worker, and cache downloaded files in Origin Private File System / Cache API.
• Subtle tokenizer or RoPE mismatches: Minor differences in regex pre-tokenization, special tokens, or interleaved vs. split-half RoPE silently garble outputs. Mitigation: Assert exact token-ID equality before layer 0 and compare per-layer hidden states against PyTorch during CI bring-up.
• Noisy CI benchmark runners: Shared GitHub-hosted runners fluctuate in CPU speed and memory bandwidth. Mitigation: Record runner hardware metadata in every benchmark JSON file, report median and IQR across repeated runs, and keep hard CI gates on correctness and bundle size while surfacing latency regressions as warnings.
