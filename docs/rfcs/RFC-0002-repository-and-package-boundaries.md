# RFC-0002: Repository layout, package boundaries, and the zero-unsafe core

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M1

## Summary

The repository is one Blood workspace. A single library package, `bt`, holds all tensor, model, tokenizer, and parser code and is granted no host capability and no `ffi`. Every operating-system or browser contact lives in separate packages. The compiler, not review, enforces the PRD's zero-unsafe requirement.

## Motivation

PRD FR 6 requires that tensor math, `nn` layers, tokenizer, and safetensors parsing compile without `std.Unsafe`. PRD section 4 names ten modules. The question is where package boundaries fall, because in Blood the package is the unit at which capabilities and unsafe access are granted.

In 0.0.28 a package whose manifest declares no `ffi` cannot name or provide `std.Unsafe`; `blood check` rejects it with `service_wiring`. A package with `caps: []` cannot provide host services such as the file system. Placing the core in such a package turns FR 6 into a compile error.

## Goals

- A core package that cannot contain unsafe code or ambient host access.
- One obvious directory for each PRD module.
- Short public names, because the language has no imports.

## Non-Goals

- Publishing to a registry. None exists; consumers use a Git tag.
- Splitting the core into independently versioned packages.

## Proposed Design

### Tree

```text
workspace.blood            toolchain pin, members, grants
lib/                       package bt           caps: []   no ffi   namespace bt
  tensor/                  bt            Tensor, Layout, DType, KvCache, BufferPool
  ops/                     bt.ops        kernels
  autograd/                bt.autograd   tape, backward rules
  nn/                      bt.nn, bt.nn.functional
  hub/                     bt.hub        safetensors, config, tokenizer
  models/                  bt.models     llama, generate, sampler
host/                      package bloodtorch_host   caps: [.Fs, .Net, .Clock, .Random, .Env]
wasm/                      package bloodtorch_wasm   ffi symbols bt_*
cli/                       package bloodtorch_cli    program bloodtorch
bench/                     package bloodtorch_bench
spec/                      Lean 4 project
fixtures/                  golden files and their manifest
tools/                     Python scripts that generate goldens; never shipped
site/                      static site sources; output goes to site/dist
docs/                      this corpus
```

### Dependency rule

```text
cli, bench -> host -> lib
wasm -------------> lib
lib -> regex (first-party package, caps: [])
host -> tls, tls.io (first-party packages, for downloads)
```

`lib` depends on nothing that performs I/O. An edge from `lib` to `host`, `wasm`, or any package with a non-empty capability list is a defect.

### Manifests

The core manifest, in full:

```text
Package {
    name: "bt"
    version: "0.1.0"
    caps: []
    deps: [
        Dep { name: "regex", source: .Blood, caps: [] }
    ]
}
```

`bloodtorch_wasm` declares `ffi: Ffi { symbols: ["bt_*"] }` because it exports and imports C-ABI symbols. It must still contain no `std.Unsafe`; buffers cross the boundary as `[u8]` parameters, which the compiler converts without raw pointers. A source gate checks this package because the compiler would permit it there.

### Namespace

Public names live under `bt`: `bt.Tensor`, `bt.zeros`, `bt.nn.Linear`, `bt.nn.functional.silu`. The package is called `bt` too, because Blood refuses a fetched package that declares anything outside its own name. The two may differ only inside one workspace. This mirrors `import torch as bt` closely enough that the migration guide can present a one-token substitution.

### Visibility

Every exported item is marked `pub` and every other item `priv`. Bare items currently parse as public upstream and are planned to become private, so a bare top-level item is a lint failure here.

### Ignore rules

The current `.gitignore` excludes `site/`, which would hide the site sources. Implementation replaces that line with `site/dist/` and adds `.blood/` and `.lake/`.

### Failure modes

| Failure | Response |
|---|---|
| Core code needs a host service | `blood check` fails with `service_wiring` |
| Core code uses `std.Unsafe` | `blood check` fails with `service_wiring` |
| `ffi` or a capability is added to the core manifest | The manifest gate in CI compares the two fields with their required values and fails |
| `std.Unsafe` appears in `wasm/` or `host/` | The source gate fails; an exception requires amending this RFC |

## Alternatives Considered

- **One package for everything.** Simplest manifest. Rejected: the CLI needs the file system and the wasm entry points need `ffi`, so the core would be granted both and FR 6 would rest on review.
- **One package per PRD module.** Finer capability control. Rejected: no core module needs a capability another lacks, private helpers could not be shared, and private struct fields can be written only inside their namespace and package.
- **Package `bloodtorch` with namespace `bt`.** The first choice. Rejected: it works in this workspace and fails for everyone who fetches the package.
- **Namespace `bloodtorch`.** Self-explanatory. Rejected: with no imports, every call site pays for the name, against the PRD's familiarity goal.

## Drawbacks

- The host/core split forces `HubIO` to be a service even where a direct file read would be shorter.
- A two-letter namespace can collide with another package that chooses it. Names are global across packages in a build, and `bt` is now the package name as well.

## Migration / Rollout

First implementation change. The workspace lands with empty modules and passing gates before any kernel is written.

## Testing Strategy

- Manifest gate: parse `lib/package.blood`; assert `caps` is `[]` and `ffi` is absent.
- Negative fixture: a copy of the core manifest plus one function that needs `std.Unsafe` must be refused.
- Source gate: `std.Unsafe` occurs nowhere under `lib/`, `host/`, `wasm/`, `cli/`, or `bench/`.
- Dependency gate: the `deps` of `lib/package.blood` equal the allow-list `["regex"]`.

## Open Questions

None.

## References

- PRD FR 3, FR 6, section 4.
- [Architecture](../spec/01-architecture.md), [Security](../spec/06-security.md).
- [RFC-0001](RFC-0001-language-target-and-toolchain-pin.md).
