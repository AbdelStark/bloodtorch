<p align="center">
  <a href="https://abdelstark.github.io/bloodtorch/">
    <img src="branding/social/card.png" alt="bloodtorch. Open weights, held to the light. Pre-alpha." width="840">
  </a>
</p>

<h1 align="center">bloodtorch</h1>

<p align="center">
  <strong>Tensors, autograd and language-model inference in pure Blood, with an API you already know from PyTorch.</strong>
</p>

<p align="center">
  <a href="https://github.com/AbdelStark/bloodtorch/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AbdelStark/bloodtorch/ci.yml?branch=main&label=CI&style=for-the-badge&labelColor=090909" alt="CI status of main"></a>
  <a href="#status"><img src="https://img.shields.io/badge/status-pre--alpha-C20F25?style=for-the-badge&labelColor=090909" alt="Status: pre-alpha"></a>
  <a href="https://github.com/anomalyco/blood/releases"><img src="https://img.shields.io/badge/Blood-0.0.28-8A6100?style=for-the-badge&labelColor=090909" alt="Blood 0.0.28"></a>
  <a href="spec/"><img src="https://img.shields.io/badge/Lean-4.37.0-8A6100?style=for-the-badge&labelColor=090909" alt="Lean 4.37.0"></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT_or_Apache--2.0-8A6100?style=for-the-badge&labelColor=090909" alt="License: MIT or Apache-2.0"></a>
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> &middot;
  <a href="#the-api"><strong>Example</strong></a> &middot;
  <a href="#checkpoints"><strong>Checkpoints</strong></a> &middot;
  <a href="#status"><strong>Status</strong></a> &middot;
  <a href="SPEC.md"><strong>Spec</strong></a> &middot;
  <a href="https://abdelstark.github.io/bloodtorch/"><strong>Website</strong></a> &middot;
  <a href="CONTRIBUTING.md"><strong>Contributing</strong></a>
</p>

An open model is a file of numbers and a modest amount of arithmetic. bloodtorch writes that arithmetic so that you can read all of it: no C++ underneath, no Python on top, no unsafe code in the library. PyTorch is the reference it is tested against, and a Lean 4 model settles what the indices should do.

> [!IMPORTANT]
> bloodtorch is pre-alpha. It generates text from two small models, on one CPU thread or in a browser. No interface is stable. [Limits](#limits) has the rest.

## Quick start

The [release](https://github.com/AbdelStark/bloodtorch/releases/tag/v0.1.0) has the command for Linux x86-64 and Apple Silicon. [Installation](docs/guides/installation.md) shows how to use it. To build it yourself, you need [Blood](https://github.com/anomalyco/blood) and a C compiler (Clang 16 or later on Linux), on Linux or an Apple Silicon Mac.

```sh
git clone https://github.com/AbdelStark/bloodtorch && cd bloodtorch
blood toolchain install 0.0.28
blood run --release bt.cli.main -- run HuggingFaceTB/SmolLM2-135M-Instruct --download \
  --prompt "What is the capital of France?"
```

```text
The capital of France is Paris.
```

The first run downloads 271 MB from Hugging Face into its usual cache. Without `--download` the command opens no connection. The default is greedy decoding, so the same prompt gives the same text. The model is small and often wrong. [Command line](docs/guides/cli.md) has every option, and the [playground](https://abdelstark.github.io/bloodtorch/playground.html) runs the same model in a browser.

To compare the library with what PyTorch computed for small Llama and Qwen2 models:

```sh
blood run --release bt.bench.parity.main -- llm --case tiny
```

```text
llm: 12 passed, 0 failed, 0 pending
```

`ops` and `grads` in place of `llm --case tiny` do the same for single operations and for gradients.

## The API

```blood
namespace hello

pub fn main() -> u8 needs { std.sys.Stdio } {
    try {
        provide { bt.Device.CpuHost, bt.Autograd.Record } {
            let x = bt.requires_grad(bt.tensor([1.0, 2.0, 3.0], [3])?)
            let loss = bt.sum(bt.mul(x, x)?, .None, false)?   // loss = (x * x).sum()
            let grads = bt.backward(loss)?                    // loss.backward()
            let dx = grads.wrt(x) ?? fail std.NotFound {}     // x.grad
            std.sys.Stdio.write_out("${bt.to_vec(dx)}\n")?
        }
        0
    } catch { _ => 1 }
}
```

```text
[2.0, 4.0, 6.0]
```

Two things differ from PyTorch on purpose. A wrong shape is a value that you handle with `?`, not an exception. And gradients are recorded only where you `provide` recording, so inference code cannot build a graph by accident. [Migration from PyTorch](docs/guides/migration.md) maps the names you know.

To run the example, make a `hello/` directory with that file as `main.blood` and this `package.blood`:

```blood
Package {
    name: "hello"
    entry: "hello.main"
    caps: [.Stdio]
}
```

Then add [version 0.1.0](https://github.com/AbdelStark/bloodtorch/releases/tag/v0.1.0), whose package is called `bt`, and run it. Any interface can still change.

```sh
cd hello
blood pkg add github:AbdelStark/bloodtorch@v0.1.0 --path lib --name bt
blood run
```

## Checkpoints

Version 0.1 supports two unmodified checkpoints from Hugging Face:

| Model | Architecture | Weights |
|---|---|---|
| SmolLM2-135M-Instruct | Llama | 269 MB |
| Qwen2.5-0.5B-Instruct | Qwen2 | 988 MB |

CI on `main` loads both, and compares hidden states, logits and generated token ids with PyTorch. Other checkpoints of these architectures may load, and none is tested. [Loading](docs/guides/loading.md) shows how to load a safetensors checkpoint, in one file or in shards, and [Generation](docs/guides/generation.md) how to generate from the library.

## Status

| Part | State |
|---|---|
| Tensors | Views, broadcasting, `f32`, `f16` and `bf16` storage |
| Operations | Matrix product, attention, norms, activations, rotary positions |
| Autograd | Backward pass, checked against PyTorch gradients |
| Checkpoints | Validation and loading of safetensors, download over HTTPS |
| Text | Byte-level BPE, ChatML templates, greedy and top-p sampling |
| Programs | `bloodtorch run`, and the playground in WebAssembly |
| Missing | A stable interface, threads, quantization |

The [issues](https://github.com/AbdelStark/bloodtorch/issues) are newer than this table.

## Limits

- One thread, on the CPU. On an Apple M4 Max with SmolLM2-135M-Instruct and a prompt of 128 tokens, a new token takes 19 ms (median). [The budget](docs/spec/08-performance-budget.md#budgets) has every measured value.
- No optimizer, no data loader, no GPU. Training at scale is not a goal of 0.1.
- One prompt at a time. The command keeps no chat history.
- A parity case that does not pass is listed in [fixtures/pending.json](fixtures/pending.json), not hidden.

## How it is checked

```mermaid
flowchart LR
    P[PyTorch goldens] --> C{within tolerance?}
    L[Lean model] --> C
    B[Blood kernels] --> C
    B --> W[same kernels in WebAssembly] --> C
```

A kernel may not edit its own judge: the goldens, the Lean model and the reference kernels change in separate pull requests, and a gate refuses anything else.

The [theorems](spec/README.md#what-is-proved) say that views and broadcasts stay inside their buffer, that broadcasting is associative and commutative, and that a position in causal attention depends only on itself and what came before. **They are about the Lean model, not about the Blood code**, and nothing in them bounds floating-point error.

## Repository layout

| Directory | Contents |
|---|---|
| `lib/` | The library, package `bt`: no host access, no foreign functions |
| `host/` | Files, network, clock and randomness |
| `wasm/` | WebAssembly build and its interface |
| `cli/` | The `bloodtorch` command |
| `bench/` | Benchmarks and the parity runner |
| `spec/` | Lean 4 model and proofs |
| `fixtures/` | Goldens, tolerances and pinned checkpoint headers |
| `tools/` | Python scripts that make fixtures, and the CI gates |
| `docs/` | Guides, specification, RFCs and roadmap |
| `site/` | Website |

## Development

```sh
blood check && blood lint && blood test --release
python3 tools/ci/policy.py
```

[docs/development.md](docs/development.md) has the full setup, [CONTRIBUTING.md](CONTRIBUTING.md) the rules for changing a kernel, and [AGENTS.md](AGENTS.md) the short version for coding agents. [CHANGELOG.md](CHANGELOG.md) says what changed. Report vulnerabilities as [SECURITY.md](SECURITY.md) describes.

## Citation

To cite bloodtorch, use the "Cite this repository" button on GitHub, or [CITATION.cff](CITATION.cff). Name the version or the commit that you used.

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

## The other four

bloodtorch is one of five experiments in the same language, each with a Lean model beside the code: [sanguine](https://github.com/AbdelStark/sanguine) (post-quantum cryptography), [bloodline](https://github.com/AbdelStark/bloodline) (simulation testing for distributed protocols), [hemoterm](https://github.com/AbdelStark/hemoterm) (a terminal coding agent), [hematome](https://github.com/AbdelStark/hematome) (a WebAssembly sandbox). Their [shared site](https://abdelstark.github.io/blood-arc/) shows them side by side.
