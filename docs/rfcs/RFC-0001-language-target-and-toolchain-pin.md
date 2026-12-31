# RFC-0001: Language target, toolchain pin, and PRD notation mapping

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M1

## Summary

BloodTorch v0.1 targets the Blood language implemented by `github.com/anomalyco/blood`, pinned to compiler release 0.0.28. This RFC records why that implementation is the one the PRD means, translates the PRD's effect notation into the language's actual constructs, and defines how the pin moves.

## Motivation

Two unrelated languages are named Blood, and the PRD uses vocabulary from both:

| PRD phrase | `anomalyco/blood` 0.0.28 | `jkindrix/blood` (2026-12-12) |
|---|---|---|
| `wasm32-unknown-unknown` target (PRD header, FR 9) | Supported and tested upstream | No WebAssembly backend |
| `std.Unsafe` (PRD header, FR 6) | Exists with this exact name | Absent |
| Package manager, HTTP and regex libraries | Present | Absent |
| `/ {Device}`, `/ pure` effect rows (FR 3) | Absent; `needs { Device }` | Present |
| Multiple dispatch (section 1) | Absent; static dispatch only | Partial: `impl` methods only |
| Pre-alpha | Self-described "early pre-alpha" | "Pre-release research compiler" |

The WebAssembly target is a hard requirement of milestones M2 and M5. The notation is not: it states an intent (effects visible in signatures) that the first language satisfies with different syntax. An implementer who guesses wrong writes code that cannot compile, so the choice is locked here.

## Goals

- Name one compiler, one version, and one way to change it.
- Map every PRD language concept to a construct that exists in the pinned compiler.
- State which PRD concepts have no equivalent and what replaces them.

## Non-Goals

- Supporting more than one compiler release at a time.
- Source compatibility with any other language named Blood.

## Proposed Design

### Pin

The root `workspace.blood` carries `toolchain: "0.0.28"`. `package.lock` pins first-party packages, which resolve to the same release tag. CI installs exactly the pinned version and fails if `blood --version` reports another.

### Notation mapping

| PRD concept | BloodTorch construct |
|---|---|
| Effect `Device`, `Autograd`, `Rng`, `HubIO` | `pub service bt.Device { ... }` and so on ([RFC-0005](RFC-0005-services-as-effects.md)) |
| Effect row `/ {Device}` | `needs { bt.Device }` clause |
| `/ pure` | No `needs` clause. The compiler rejects a call to a service operation from such a function |
| Effect handler | `layer`, installed with `provide { ... } { ... }` |
| `LoadError` effect | `fails { bt.hub.LoadError }` clause |
| Multiple dispatch over dtype and layout | `match` on a closed `enum`, plus static trait dispatch ([RFC-0003](RFC-0003-tensor-dtype-and-views.md)) |
| Linear ownership | `linear struct`, consumed exactly once ([RFC-0008](RFC-0008-kv-cache-and-buffer-pool.md)) |

### Language constraints that shape the design

These were established by compiling probes against 0.0.28 ([evidence](../spec/11-feasibility-evidence.md)). Each one eliminates a design that a PyTorch developer would try first.

| Id | Constraint | Consequence |
|---|---|---|
| LANG-1 | Trait methods cannot declare `needs` | `Module` cannot have a polymorphic `forward` ([RFC-0007](RFC-0007-module-protocol.md)) |
| LANG-2 | A stored closure cannot capture | The autograd tape stores operation records, not backward closures ([RFC-0006](RFC-0006-autograd-tape.md)) |
| LANG-3 | No operator overloading | `a.add(b)`, not `a + b`; documented in the migration guide |
| LANG-4 | No mutable globals | Wasm sessions live behind opaque handles ([RFC-0015](RFC-0015-wasm-abi-and-playground.md)) |
| LANG-5 | No imports; names are fully qualified | The public namespace is the short `bt` ([RFC-0002](RFC-0002-repository-and-package-boundaries.md)) |
| LANG-6 | No `bf16` primitive; `f16` exists | `bf16` is stored as `u16` bit patterns ([RFC-0003](RFC-0003-tensor-dtype-and-views.md)) |
| LANG-7 | WebAssembly is single-threaded | v0.1 kernels are single-threaded on every target ([RFC-0004](RFC-0004-numerical-contract-and-kernels.md)) |

### Moving the pin

A pin change is its own pull request. It contains the version bump, the regenerated `package.lock`, any mechanical source rewrite, and nothing else. It merges only when every gate in [RFC-0017](RFC-0017-ci-gates-isolation-and-site.md) passes, including the bit-level parity gate, because a compiler release can change code generation.

### Failure modes

| Failure | Response |
|---|---|
| Upstream release removes a construct in use | Stay on the pin; upgrade in a dedicated pull request |
| Upstream deletes the release archive | CI cache serves short term; [RFC-0002](RFC-0002-repository-and-package-boundaries.md) forbids vendoring the compiler, so the fallback is building the tag from source |
| Miscompilation found | Add the reduced program as a regression test, report upstream, and choose the next good release |

## Alternatives Considered

- **`jkindrix/blood`.** Its effect rows match the PRD's notation literally. Rejected: it has no WebAssembly backend, so M2 and M5 would be impossible, and its documentation lists effect values wider than eight bytes and runtime dispatch as unsupported.
- **Track the latest upstream release.** Upstream published releases 0.0.19 through 0.0.28 between 2026-12-22 and 2026-12-30, with no compatibility promise before 1.0. Rejected: unrelated breakage would land in arbitrary pull requests.
- **Vendor the compiler source.** Gives full control. Rejected: a compiler tree of several million lines is not maintainable by this project.

## Drawbacks

- The project inherits every defect in a pre-alpha compiler, including documented gaps in the ownership checker.
- The PRD's notation does not appear in the code. Readers need the mapping table.

## Migration / Rollout

The first implementation pull request creates `workspace.blood` with the pin. No code exists to migrate.

## Testing Strategy

- CI asserts that `blood --version` starts with `blood 0.0.28`.
- `compiler_contract_tests.blood` pins the constraints this design relies on positively: a stateful layer records across calls, a pure layer can be provided from a non-root function, and an `[f32]` view of a `Vec<f32>` borrows without allocating (`std.perf.heap_allocs()` is unchanged).
- A negative fixture package that requests `std.Unsafe` without `ffi` must fail `blood check` with `service_wiring`.

## Open Questions

- **OQ-1.** When should the pin first move after v0.1 work starts? Owner: AbdelStark. Resolved: after v0.1.0. The pin is Blood 0.0.28, which was still the newest release when M5 was completed on 2026-12-31, so there was nothing to move to.

## References

- PRD sections 1, 2, and 3.
- `anomalyco/blood` at tag `v0.0.28`: `docs/targets.md`, `docs/guide/effects.md`, `docs/guide/traps.md`.
- `jkindrix/blood`: `README.md` status table.
