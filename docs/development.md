# Development

## Toolchain

BloodTorch builds with exactly one compiler release, pinned in `workspace.blood` ([RFC-0001](rfcs/RFC-0001-language-target-and-toolchain-pin.md#pin)). With any Blood release installed from [`anomalyco/blood`](https://github.com/anomalyco/blood/releases):

```sh
blood toolchain install 0.0.28
blood --version            # inside the repository: blood 0.0.28 (...)
```

`blood` reads the pin and switches to the matching release by itself. It asks before downloading one, and refuses to download without a terminal, so install the release first in scripts. The environment variable `BLOOD_TOOLCHAIN` overrides the pin; leave it unset.

### Upgrading the pin

A pin change is its own pull request with nothing else in it ([RFC-0001](rfcs/RFC-0001-language-target-and-toolchain-pin.md#moving-the-pin)):

1. Install the release. Preview the source changes with `blood rewrite --to <version>`, then add `--apply`, which also moves the pin in `workspace.blood`.
2. Run `blood pkg lock`.
3. Replace the digests in `.github/actions/setup-blood/SHA256SUMS` with those of the new archives.
4. Run `tools/ci/check_toolchain.sh`, and then every gate below.

`lib/compiler_contract_tests.blood` holds one test for each compiler behavior that the design depends on. If one fails, the release breaks an assumption of an RFC: stay on the old pin, or change that RFC first.

WebAssembly builds also need a Clang with the wasm32 backend and `wasm-ld`. The macOS system compiler has neither. Install LLVM, then point the build at it:

```sh
brew install llvm lld
export PATH="/opt/homebrew/opt/llvm/bin:$HOME/.blood/bin:$PATH"
export BLOOD_CC=/opt/homebrew/opt/llvm/bin/clang
export BLOOD_WASM_LD=wasm/wasm-ld
export BLOOD_WASM_LD_REAL=/opt/homebrew/bin/wasm-ld
```

On Linux, the distribution Clang and `lld` packages provide both. `BLOOD_CC` selects the compiler. `wasm/wasm-ld` calls `wasm-ld` with `--allow-undefined`, which the host imports need. `BLOOD_WASM_LD_REAL` names the real linker when it is not on `PATH`. `python3 tools/fetch_tokenizers.py` downloads the pinned `tokenizer.json` files. `python3 tools/fetch_models.py` downloads the pinned checkpoints. `node wasm/test/parity.mjs` builds the module, checks the import and export list, and runs the operation cases and the tokenizer suite. `node wasm/test/abi.mjs` loads a tiny checkpoint through mocked host imports and checks the RFC-0015 model ABI. `node --test site/test` checks the inference worker protocol. `npm ci --prefix site` installs Playwright. `site/node_modules/.bin/playwright install chromium firefox webkit` installs the browsers. `node site/test/storage.browser.mjs` checks download, storage, and local files in headless Chrome. `node site/test/playground.browser.mjs` checks the playground page in headless Chrome. `node site/test/engines.browser.mjs` runs the tiny model in headless Chromium, Firefox, and WebKit through both sources, and fails on a content security policy violation. `node site/test/engines.browser.mjs --reference` repeats eight greedy tokens of SmolLM2-135M-Instruct in Chromium. `node bench/wasm/run.mjs` measures the RFC-0016 protocol in Node and writes a `bench.v1` snapshot.

The scripts in `tools/` need [uv](https://docs.astral.sh/uv/), which installs their pinned Python packages, PyTorch among them. [tools/README.md](../tools/README.md) explains how to regenerate fixtures.

## Commands

Run from the repository root:

| Command | Purpose |
|---|---|
| `blood check` | Type, ownership, and capability checks for every package |
| `blood lint` | Style and dead-code lints |
| `blood test` | All tests, unoptimized |
| `blood test --release` | All tests, optimized, as shipped |
| `blood test lib -k <text>` | Tests of one package whose name contains the text |
| `blood test lib/hub --fuzz 60s` | Mutation fuzz of the header, index, configuration, and tokenizer parsers |
| `blood test cli --release` | Command-line tests |
| `blood run --release bt.cli.main -- run <model> --prompt <text>` | Generate text from a local checkpoint |
| `blood pkg lock` | Regenerate `package.lock` after a manifest or pin change |

## Packages

| Directory | Package | Namespace | Host access |
|---|---|---|---|
| `lib` | `bt` | `bt` | None, and no `ffi` |
| `host` | `bloodtorch_host` | `bt.host` | Files, network, clock, randomness, environment |
| `wasm` | `bloodtorch_wasm` | `bt.wasm` | Exported and imported `bt_*` symbols only |
| `cli` | `bloodtorch_cli` | `bt.cli` | As `host`, plus standard streams |
| `bench` | `bloodtorch_bench` | `bt.bench` | As `host`, plus standard streams and child processes, to describe the machine in [snapshots](../bench/README.md) |

Code that needs unsafe access or a host service does not compile in `lib`: `blood check` reports `service_wiring`. Move the code to `host` or `wasm`, or ask for a service with `needs`. Do not add a capability to `lib/package.blood` ([RFC-0002](rfcs/RFC-0002-repository-and-package-boundaries.md)).

## Gates

Every pull request runs these jobs from `.github/workflows/ci.yml`. [RFC-0017](rfcs/RFC-0017-ci-gates-isolation-and-site.md#gates) defines the full set; a gate is listed here once it exists.

| Gate | Runners | Local equivalent |
|---|---|---|
| `core` | Linux x86-64, macOS arm64 | `tools/ci/check_toolchain.sh && blood check && blood lint && blood test --release` |
| `spec` | Linux x86-64 | See [spec/README.md](../spec/README.md#checks) |
| `isolation` | Linux x86-64, pull requests only | `python3 tools/ci/isolation.py origin/main HEAD` |
| `policy` | Linux x86-64 | `python3 tools/ci/policy.py`, `python3 tools/ci/compile_fail.py`, `python3 tools/ci/effects.py`, and in `tools/`: `uv run python -m unittest discover tests`, `uv run python fixtures.py`, `uv run python generate.py ops --check`, `uv run python generate.py grads --check`, `uv run python generate.py tiny --check`, `uv run python generate.py tokenizer --check`, and `uv run python generate.py llm --check` |
| `wasm` | Linux x86-64 | `python3 tools/fetch_tokenizers.py && python3 tools/fetch_models.py && node wasm/test/parity.mjs && node wasm/test/abi.mjs && node --test site/test && node bench/wasm/test.mjs && node bench/wasm/run.mjs --out runs/wasm.json` |
| `parity` | Linux x86-64, macOS arm64 | `python3 tools/fetch_tokenizers.py`, then `blood run --release bt.bench.parity.main -- ops`, `grads`, `lean`, `tokenizer`, `tokenizer --case codepoints`, `llm --case tiny`, and `fingerprint` |
| `model` | Linux x86-64 | `python3 tools/fetch_models.py`, then `blood run --release bt.bench.parity.main -- llm --case smollm2-135m-instruct`. On `main` and nightly, also `llm --case qwen2.5-0.5b-instruct` |
| `bench` | Linux x86-64, macOS arm64 | `python3 tools/fetch_models.py`, then `blood run --release bt.bench.main -- run --out runs/native.json` and `uv run --locked --directory tools python ci/bench_gate.py check ../runs/native.json --native-allocs` |
| `site` | Linux x86-64 | `npm ci --prefix site`, `site/node_modules/.bin/playwright install chromium firefox webkit`, `uv run --locked --directory tools python snippets.py`, then `node site/test/storage.browser.mjs`, `node site/test/playground.browser.mjs`, and `node site/test/engines.browser.mjs`. Nightly also runs `node site/test/engines.browser.mjs --reference` |
| `pages` | Linux x86-64 | `uv run --locked --directory tools python snippets.py`, then `site/demo/build.sh` and `node site/test.mjs` |

The `required` job fails unless every active gate succeeded; a skipped gate counts as a failure. Branch protection of `main` requires this job, on a branch that is up to date, for everyone including administrators. `tools/ci/required.py` lists the active gates and those still to come.

### Deployment

A push to `main` publishes the [site](https://abdelstark.github.io/bloodtorch/) after every gate has passed. The steps are in `ci.yml`:

1. `wasm` tests `bloodtorch.wasm`, records its SHA-256 and uploads it. `bench` and `wasm` upload their snapshots.
2. `pages` builds the site from these files. It does not build the module again, and it fails if the module in the site has another SHA-256. It also runs for a pull request, which publishes nothing.
3. `deploy` publishes that build. It alone has the permission to do so.

Nothing is published in these cases:

- A gate failed, or `pages` did.
- `fixtures/pending.json` has entries. `deploy` is skipped and the run stays green, because `main` is in this state between the two pull requests of a [semantic change](../CONTRIBUTING.md).
- The published commit is not an ancestor of this one. `deploy` fails. This happens when somebody starts an old run again.

To see what is published, open [`data/build.json`](https://abdelstark.github.io/bloodtorch/data/build.json). It has the commit and the SHA-256 of each module. The footer of each page has the commit too.

To go back to an earlier state, revert the commit on `main`. To build the site with the snapshots of a run, download its `bench-*` artifacts to `runs/bench` and run `BENCH_ARTIFACTS=runs/bench node site/build.mjs --serve`.

### Releasing

[The release checklist](spec/09-release-and-versioning.md#release-checklist) comes first. Then push a tag on a commit of `main` whose `ci` run has passed:

```sh
git tag -a v0.1.0-alpha.1 -m v0.1.0-alpha.1 && git push origin v0.1.0-alpha.1
```

`.github/workflows/release.yml` does the rest, except the last step:

1. `build` runs `tools/release.sh` on Linux and macOS and attests both archives. The script fails if the version of a package is not the one in the tag.
2. `run` starts each archive on a machine without the toolchain and compares the answer to a prompt. On Linux it does so in a Debian 12 image, and again in an emulator of a processor without AVX2.
3. `draft` takes `bloodtorch.wasm` and the snapshots from the `ci` run of that commit, writes `SHA256SUMS`, and drafts the release. It fails if that run has not passed or if `fixtures/pending.json` has entries.
4. Read the draft on GitHub, write its text and publish it.

A tag never moves. If a release is wrong, delete the draft, fix the problem and use the next version.

To check a downloaded archive: `gh attestation verify <archive> --repo AbdelStark/bloodtorch`. To build one locally: `tools/release.sh 0.1.0-alpha.1`. A pull request that changes the script or the workflow runs steps 1 and 2 without attestation.

### Scheduled jobs

Every night, and when someone starts the `ci` workflow by hand, three more jobs run on Linux x86-64. They do not block a pull request.

| Job | Purpose | Local equivalent |
|---|---|---|
| `fuzz` | Mutates checkpoint and tokenizer files | `blood test lib/hub --fuzz 60s` |
| `debug` | Runs the numeric tests without optimization, so that a result that depends on the optimizer is found (TST-7) | `blood test lib/tensor lib/ops lib/autograd lib/nn lib/models --dev` |
| `negative` | Shows that the gates can fail. It breaks a copy of the last commit in one way at a time: an unproved lemma, a core manifest with `ffi`, a flipped golden bit, and an extra WebAssembly import. The gate must fail and name the cause | `python3 tools/ci/negative.py` |

A gate that lets one of these through is a defect of the gate. When you add a gate, add a case to `tools/ci/negative.py`.

### Programs that must not compile

Part of the specification is enforced by the compiler. `tools/ci/compile_fail.py` runs `blood check` on every package in `tools/ci/negative` and compares the diagnostic code. It does not compare the wording. To add a fixture, copy one of the directories and set the package name in `package.blood` and both namespaces. Then write:

- `refused.blood`: the program. Its first line says what is wrong, and starts with the identifier of the invariant if there is one. Its second line is `// Must be refused with <code>.`
- `accepted.blood`: the same program with only the mistake corrected. It must compile, so the first program is refused for the stated reason and no other.

### Effects

[effects.md](effects.md) lists the `needs` clause of every public function. `python3 tools/ci/effects.py` fails when the code differs from it, so a new effect is visible in review. After an intended change, run it with `--write` and commit the table. The script also builds one program under `Autograd.NoGrad` and one under `Autograd.Record`, and fails if the first contains tape code.

### Benchmark warnings

CI writes one `bench.v1` snapshot per target and uploads it as an artifact. It does not commit the snapshot. `tools/ci/bench_gate.py check` fails the job when the snapshot is missing or malformed, when peak memory exceeds PB-7, when decode allocates after warmup (PB-8), or when `bloodtorch.wasm` gzip size exceeds PB-9.

When a previous snapshot of the same target is available, `bench_gate.py warn` runs `bloodtorch-bench compare`. A timing regression prints a line that starts with `regression:` and a GitHub warning annotation. The job still passes. A refusal, such as a different CPU, skips the comparison. Read the annotation on the pull request checks page; it names the benchmark, the two medians, and the unit.

CI installs the toolchain through `.github/actions/setup-blood`, which accepts only the archives listed in its `SHA256SUMS`. A pin change updates that file. Tests run without a network connection. Nothing is retried: a flaky test is a defect.

### Parity reports

`bloodtorch-parity` runs every trace of a suite through the library and compares the outputs with PyTorch (`ops`), PyTorch gradients and central differences (`grads`), the Lean specification (`lean`), the tokenizer suite (`tokenizer`), the assigned code-point sweep (`tokenizer --case codepoints`), or the tiny Llama and Qwen2 models and the pinned checkpoints (`llm`):

```sh
blood run --release bt.bench.parity.main -- ops
blood run --release bt.bench.parity.main -- grads
blood run --release bt.bench.parity.main -- lean --case linear/2x16x3 --report runs/lean.txt
blood run --release bt.bench.parity.main -- tokenizer
blood run --release bt.bench.parity.main -- tokenizer --case codepoints
blood run --release bt.bench.parity.main -- llm --case tiny
blood run --release bt.bench.parity.main -- llm
blood run --release bt.bench.parity.main -- fingerprint
```

`llm` without `--case tiny` also loads the pinned checkpoints from `.cache/models`, compares hidden states and logits at every RFC-0011 probe point, and checks greedy ids for every prompt. `python3 tools/fetch_models.py` downloads those files if they are missing and checks each digest. The `parity` gate runs `llm --case tiny`. The `model` gate runs SmolLM2 on every pull request, and Qwen2.5 on `main` and nightly.

`--case` takes `<case>` or `<op>/<case>`. Each output gets a line with its largest error, and each problem a line that starts with `FAIL`:

```text
        silu/3 out: max error 3.0517578125e-5 at 2, got 0.0 (00000000), want 3.0517578e-5 (38000000)
FAIL    silu/3: output out is out of tolerance
pending add/1: not implemented
ops: 94 passed, 1 failed, 104 pending
```

The position counts elements in row-major order. Values appear in decimal and as the bit pattern of `f32`, to which half-precision outputs are widened. The tolerances are in `fixtures/tolerances.json`.

`pending` cases are listed in `fixtures/pending.json` and do not fail the run. When a change makes one pass, the tool fails until the entry is removed. To locate a failure, follow the [triage order](spec/07-testing-strategy.md#failure-triage).

The exit code is 0 for success, 1 for a failed case or a damaged fixture, and 2 for wrong arguments or if no case ran.
