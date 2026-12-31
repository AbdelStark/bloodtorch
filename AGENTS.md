# AGENTS.md

For coding agents, and for people in a hurry. [CONTRIBUTING.md](CONTRIBUTING.md) is the long version and wins if the two differ. [docs/development.md](docs/development.md) has the setup.

## What this is

Tensors, autograd and language-model inference in Blood, with an API that follows PyTorch. It is pre-alpha: it generates text from two small checkpoints, on one CPU thread, and no interface is stable.

## Which source wins

The references that judge a kernel (the Lean model in `spec/`, the goldens in `fixtures/`, the scalar kernels in `lib/ops/reference/`) over the kernel. The specification over the rest of the code, the code over the README. If two of them disagree, say so in the pull request.

## Commands

Blood 0.0.28, a C compiler (Clang 16 or later on Linux) and Python 3:

```sh
blood toolchain install 0.0.28
blood check
blood lint
blood test --release
blood test lib -k softmax                   # one package, tests whose name contains the text
python3 tools/ci/policy.py                  # layering, documentation comments, links, pinned actions
blood run --release bt.bench.parity.main -- ops     # also: grads, lean, llm --case tiny, llm --case smollm2-135m-instruct
python3 tools/ci/isolation.py origin/main HEAD      # after you commit
```

The fixture scripts need [uv](https://docs.astral.sh/uv/): `uv run --directory tools python fixtures.py`. Lean 4.37.0, only for `spec/`: `(cd spec && lake build)`.

## Hard rules

1. One pull request never changes both a kernel (`lib/ops/`, `lib/tensor/`) and a reference that judges it. The gate has no override.
2. A kernel change may delete entries from `fixtures/pending.json` and never add one. Goldens are generated, never edited. `fixtures/tolerances.json` changes alone.
3. `lib/` keeps `caps: []`, no `ffi` and no `std.Unsafe`. It does not print, exit or call the host.
4. Every top-level item is `pub` or `priv`, and every `pub` item in `lib/` has a documentation comment.
5. A wrong shape or a bad file is an error value, never a trap. Model files are untrusted input.
6. No model weights in git. Checkpoints are pinned by revision and hash in `fixtures/models.json`.
7. A theorem is about the Lean model. Never write that a kernel is proven.

## A pull request

One issue, one branch, and the section of the specification that it implements. A line in [CHANGELOG.md](CHANGELOG.md) if behavior, output bits, a schema or a budget changed. The title becomes the commit on `main`.

## Style

Short sentences, plain words, no dashes as punctuation. The name is always lowercase in new text. Numbers carry their conditions, and no speed is claimed until it is measured. [branding/README.md](branding/README.md) has the rest.
