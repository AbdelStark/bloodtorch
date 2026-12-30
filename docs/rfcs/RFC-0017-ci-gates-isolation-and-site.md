# RFC-0017: CI gates, change isolation, and site deployment

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M1

## Summary

Every pull request runs the same named gates. An isolation gate prevents one change from editing both a kernel and the reference that judges it. The site deploys from the default branch only after proof, parity, and wasm gates pass on the same commit.

## Motivation

PRD FR 8 locks `spec/` "read-only during Blood kernel optimization passes". Automated contributors can satisfy a failing comparison by editing the expected value, so the lock must be mechanical. PRD FR 9 permits publication "only after proof, parity, and wasm32-unknown-unknown build gates pass".

## Goals

- A kernel change cannot alter its own acceptance criteria.
- A published site corresponds to one commit whose gates passed.
- Gate names are stable, so branch protection can require them.

## Non-Goals

- Automated releases to a registry. Preview deployments. Self-hosted runners.

## Proposed Design

### Gates

| Gate | Runner | Checks | Required |
|---|---|---|---|
| `isolation` | Linux x86-64 | Path rules below | yes |
| `policy` | Linux x86-64 | Manifest, source, and dependency gates of RFC-0002; fixture digests; Markdown links | yes |
| `spec` | Linux x86-64 | `lake build`, axiom audit, trace regeneration | yes |
| `core` | Linux x86-64 and macOS arm64 | `blood check`, `blood lint`, `blood test --release` | yes |
| `parity` | Linux x86-64 and macOS arm64 | Operations, gradients, Lean, tokenizer | yes |
| `wasm` | Linux x86-64 | Build, import and export list, Node parity, bundle size | yes |
| `model` | Linux x86-64 | Greedy parity on SmolLM2; Qwen2.5 nightly and on the default branch | yes from M4 |
| `site` | Linux x86-64 | Build, links, documentation snippets, browser tests | yes from M5 |
| `bench` | Linux x86-64 | Snapshot; warnings for timing | snapshot validity only |

All jobs run with read-only repository permission. Third-party actions are pinned by commit digest. Pull requests from forks get no secrets, and no gate needs one.

### Isolation rules

Let `K` be `lib/ops/**` and `lib/tensor/**`. Let `R` be `spec/**`, `fixtures/**`, and `lib/ops/reference/**`.

- **ISO-1.** A pull request may not change files in both `K` outside `lib/ops/reference/**` and `R`.
- **ISO-2.** A pull request that changes `fixtures/tolerances.json` changes nothing else except documentation.
- **ISO-3.** A pull request that changes the toolchain pin changes nothing in `R`.

The gate compares the merge base with the head and prints each offending path. There is no override label. A semantic change is made in two steps: first the reference and goldens, then the kernel. The gate runs its script from the base branch, so a pull request cannot weaken the rule that judges it.

Between the two steps, the kernel may legitimately disagree with new goldens. The reference pull request then lists the affected cases in `fixtures/pending.json`. The parity tool reports those cases without failing, and the following kernel pull request removes the entries. Goldens of an operation that the library does not have yet are listed in the same way until its pull request lands. An entry for a case that passes or does not exist is an error, so the list cannot outlive its reason. ISO-1 exempts `fixtures/pending.json` for deletions only. A nonempty list blocks a release and deployment.

### Deployment

```text
push to default branch
  -> gates: policy, spec, core, parity, wasm, model
  -> bench (all targets)
  -> site build with bench artifacts and bloodtorch.wasm from the wasm gate
  -> deploy to GitHub Pages
```

The deploy job alone holds `pages: write` and `id-token: write`. It depends on every gate and uses the artifact built by the `wasm` gate, not a rebuild. Deployments are serialized, and an older commit never replaces a newer one.

### Site

A static generator is not used. `site/` holds HTML, CSS, and JavaScript sources, plus Markdown rendered by a small script that uses the first-party `md` package. Output goes to `site/dist`.

| Page | Source |
|---|---|
| Landing | Side-by-side snippets, supported architectures, proof status, latest benchmark |
| Migration guide | Table of PyTorch and BloodTorch forms, and differences LANG-1 to LANG-7 |
| Guides | Installation, module authoring, services, loading, Lean parity |
| API reference | Generated from `blood map --sig --docs` |
| Benchmarks | Rendered from `bloodtorch.bench.v1` snapshots |
| Playground | [RFC-0015](RFC-0015-wasm-abi-and-playground.md) |

Dynamic claims are generated: proof status from the axiom audit and benchmark numbers from snapshots, each with its commit. The proof section states that the theorems are about the Lean model, and that differential tests connect it to the code.

Every Blood snippet in the documentation is extracted and compiled. Each Python snippet beside it runs in the golden environment, and pairs that print results are compared.

GitHub Pages cannot set cross-origin isolation headers. The single-threaded module does not need them. The page sets a content security policy with a `meta` element: scripts from the same origin plus `wasm-unsafe-eval`, and connections to the same origin and Hugging Face hosts.

### Failure modes

| Failure | Response |
|---|---|
| A gate is skipped | Treated as failure by a final `required` job that checks every result |
| Model download unavailable | Cached copy by digest; otherwise the gate fails, not skips |
| Deployment fails | The previous site stays live |
| Upstream compiler release missing | CI cache; see RFC-0001 |

## Alternatives Considered

- **Code owners approval for `spec/`.** Uses platform features. Rejected as the only control: one maintainer would approve their own change, and review is not mechanical.
- **An override label.** Rejected: labels can be applied by the automation that the rule constrains.
- **An off-the-shelf documentation generator.** Less code. Rejected: none understands Blood, and it would add a second package ecosystem to a site of a few pages.
- **Build and deploy in one job.** Rejected: build steps run third-party code and should not hold deployment permission.

## Drawbacks

- A semantic change takes two pull requests and a temporary pending entry.
- Required gates take several minutes for each change.

## Migration / Rollout

`isolation`, `policy`, `spec`, and `core` start in M1, `parity` and `wasm` in M2, `model` in M4, `site` and deployment in M5. Until a gate exists, the `required` job lists it as not yet active.

Until M5 a smaller site is published. It has a landing page, guides, and every page of the specification and the RFCs. `site/build.mjs` renders them with a small renderer of its own and no dependency, and it fails on a broken link. It writes to `site/dist`. The front page computes an attention mask with a module built from `site/demo`. The job `pages` builds it, and `deploy` needs `required` and `pages`. This is not the `site` gate: there are no browser tests, benchmarks, API reference or playground, only the snippet on the front page is compiled, and pending goldens do not block it.

## Testing Strategy

- Isolation script: table tests over path lists for ISO-1 to ISO-3, including renames, and deletions versus additions in `pending.json`.
- A scheduled job runs negative fixtures: a hidden `sorry`, a core manifest with `ffi`, a flipped golden bit, and an extra wasm import. Each must fail its gate.
- Deployment dry run on pull requests builds the site without permission to publish.

## Open Questions

None.

Resolved:

- **OQ-5.** Should branch protection require these gates for the repository owner? Yes, decided in v0.1-M1. Automation acts with the owner's credentials, so an exemption for the owner would exempt what the isolation rules constrain. Protection of `main` requires the `required` job on a branch that is up to date, applies to administrators, and forbids force pushes and deletion. It requires no approving review, because the project has one maintainer. The owner can still change the setting, which leaves a trace in the audit log.

## References

- PRD FR 8, FR 9, section 2, milestone M5.
- [Release and versioning](../spec/09-release-and-versioning.md), [Security](../spec/06-security.md).
