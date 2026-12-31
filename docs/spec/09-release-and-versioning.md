# 09 Release and versioning

## Version numbers

The project uses semantic versioning. All packages in the workspace share one version. During 0.x:

- A minor release may break the evolving API of [02](02-public-api.md#stability), with migration notes.
- A patch release does not break it.
- A change in the bits a kernel produces is a minor release, even when it stays within tolerance, because users may store results.
- Schemas and the wasm ABI have their own version numbers, which change independently.

The toolchain pin is part of a release. Changing it is a minor release until Blood reaches 1.0.

## v0.1 plan

| Milestone | Content | Release |
|---|---|---|
| v0.1-M1 | Workspace, first gates, Lean specification | none |
| v0.1-M2 | Tensor, operations, autograd, layers, parity | `v0.1.0-alpha.1` |
| v0.1-M3 | Loader and tokenizer | `v0.1.0-alpha.2` |
| v0.1-M4 | Model, generation, CLI | `v0.1.0-beta.1` |
| v0.1-M5 | Benchmarks, wasm playground, site | `v0.1.0` |

M1 and M3 can proceed in parallel after the workspace exists. M4 needs M2 and M3.

The pre-releases of M2 to M4 were not made. `v0.1.0-alpha.0` made the library available as a package, and `v0.1.0-alpha.1` is the dry run of the release workflow.

## Deprecation

In 0.x, a renamed or removed item stays for one minor release with a documentation note naming its replacement, unless keeping it would preserve a correctness or security defect. The changelog lists it under "Deprecated", then under "Removed".

## Changelog

`CHANGELOG.md` follows the Keep a Changelog layout. A pull request that changes behavior, output bits, a schema, or a budget adds an entry. Sections include "Numerics" for bit-level changes.

## Release artifacts

| Artifact | Contents |
|---|---|
| Git tag `vX.Y.Z` | Source; consumers add the package by tag |
| `bloodtorch-X.Y.Z-<target>.tar.gz` | CLI for macOS arm64 and Linux x86-64, license, notices |
| `bloodtorch-X.Y.Z.wasm` | Module as deployed |
| `SHA256SUMS` | Digests of all of the above |
| Benchmark snapshots | One per target |

Archives are built by CI from the tag with build provenance attestation. The Linux binary uses the `generic` CPU setting and is linked statically with musl, so it runs on any x86-64 processor and does not depend on the C library of a distribution. The macOS binary needs macOS 15 on Apple Silicon. The module and the snapshots are the files that the gates tested on the same commit.

The tag of a pre-release, such as `v0.1.0-alpha.1`, belongs to the version before the hyphen, which is the version in the packages.

## Release checklist

1. Every gate passes on the commit, including the nightly model and browser jobs.
2. `fixtures/pending.json` is empty.
3. Reference-machine snapshots are recorded and compared with the previous release.
4. The playground is checked by hand in Safari.
5. Changelog, version, and documentation agree; no open `priority:p0` issue remains in the milestone.
6. The tag is pushed; CI builds, attests, and drafts the release.
7. A clean machine installs the archive and completes the quick start.

A failed release is corrected by a new patch version. Tags are never moved.

## License

The project is dual-licensed under MIT or Apache-2.0, at the user's option. This is a decision made here, since the PRD does not name a license: Apache-2.0 adds a patent grant, and MIT matches the Blood toolchain. Contributions are accepted under the same terms.

Model weights are not distributed. The site names each model's license beside its download button. Binary archives include upstream notices for the Blood runtime and Unicode data.

## Contributor workflow

`CONTRIBUTING.md` states how to install the toolchains, run each gate locally with one command, and divide a semantic change into two pull requests. A pull request names the specification section it implements. `CODE_OF_CONDUCT.md` and issue templates are part of v0.1.
