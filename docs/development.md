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

WebAssembly builds also need a Clang with the wasm32 backend and `wasm-ld`. The macOS system compiler has neither. `BLOOD_WASM_LD` selects the linker.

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
| `blood pkg lock` | Regenerate `package.lock` after a manifest or pin change |

## Packages

| Directory | Package | Namespace | Host access |
|---|---|---|---|
| `lib` | `bloodtorch` | `bt` | None, and no `ffi` |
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
| `policy` | Linux x86-64 | `python3 tools/ci/policy.py`, and in `tools/`: `uv run python -m unittest discover tests`, `uv run python fixtures.py`, and `uv run python generate.py ops --check` |

The `required` job fails unless every active gate succeeded; a skipped gate counts as a failure. Branch protection of `main` requires this job, on a branch that is up to date, for everyone including administrators. `tools/ci/required.py` lists the active gates and those still to come.

CI installs the toolchain through `.github/actions/setup-blood`, which accepts only the archives listed in its `SHA256SUMS`. A pin change updates that file. Tests run without a network connection. Nothing is retried: a flaky test is a defect.
