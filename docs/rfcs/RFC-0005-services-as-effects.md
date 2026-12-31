# RFC-0005: Services as effects: Device, Autograd, Rng, HubIO, Probe

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M2

## Summary

The PRD's four effects are Blood services, declared in the core and implemented by layers chosen at the program root. A function's `needs` clause is its complete effect row. A fifth service, `Probe`, carries layer traces and timings, which the PRD requires but does not name as an effect.

## Motivation

PRD FR 3 forbids hidden device state, implicit tape mutation, and ambient randomness. PRD section 2 requires switching device without rewriting model code, `no_grad` at zero cost, and seed replay. All are instances of one mechanism: an operation the caller declares and the root supplies.

## Goals

- Any function's effects are readable from its signature and checked by the compiler.
- Tests replace any effect without global state.
- `no_grad` inference contains no tape code after compilation.

## Non-Goals

- User-defined resumable handlers. The language has none.
- Choosing a device per tensor. One device is installed for the whole computation.

## Proposed Design

### Services

```blood
namespace bt

@derive(Copy, Eq, Show) pub enum DeviceKind { Cpu, Wasm }

/// Kernel tuning for the host. It can change speed, never results (NUM-3).
@derive(Copy, Eq, Show) pub struct KernelPlan { pub weight_tile: u64 }

pub service Device {
    fn kind() -> DeviceKind
    fn plan() -> KernelPlan
}

pub service Rng {
    /// Uniform in [0, 1), 24 bits of precision.
    fn uniform() -> f32
}

pub service Autograd {
    fn enabled() -> bool
    fn leaf(shape: [u64]) -> Option<bt.autograd.NodeId>
    fn record(move op: bt.autograd.TapeOp, shape: [u64]) -> Option<bt.autograd.NodeId>
    fn take() -> bt.autograd.Tape
}

pub service HubIO {
    fn size(file: str) -> u64 fails { bt.hub.LoadError }
    /// Fills `into` completely from byte `at`, or fails.
    fn read_at(file: str, at: u64, mut into: [u8]) -> () fails { bt.hub.LoadError }
}

pub service Probe {
    fn enabled() -> bool
    fn tensor(name: str, shape: [u64], data: [f32]) -> ()
    fn begin(name: str) -> ()
    fn end(name: str) -> ()
}
```

### Layers

| Layer | Package | Behavior |
|---|---|---|
| `bt.Device.CpuHost` | core | `kind` is `Cpu`; tile size for native caches |
| `bt.Device.WasmHost` | core | `kind` is `Wasm`; tile size for a 128-bit engine |
| `bt.Autograd.NoGrad` | core | `enabled` is `false`; `record` and `leaf` return `.None`; `take` returns an empty tape |
| `bt.Autograd.Record` | core | Appends to a tape held in the layer's state |
| `bt.Rng.Replay(seed: u64)` | core | Deterministic stream from `std.rand.seeded(seed)` |
| `bt_host.RngLive` | host | Draws one seed from `std.sys.Random`, reports it, then behaves as `Replay` |
| `bt.HubIO.Mem(files)` | core | In-memory files for tests |
| `bt_host.HubDir(root)` | host | Reads files in one directory |
| `bt_host.HubHttp(remote)` | host | Fetches a missing file over HTTPS, then reads through `HubDir` ([RFC-0009](RFC-0009-checkpoint-loading.md)) |
| `bt_wasm.HubBrowser` | wasm | Synchronous host imports ([RFC-0015](RFC-0015-wasm-abi-and-playground.md)) |
| `bt.Probe.Off` | core | `enabled` is `false`; other operations do nothing |
| `bt.Probe.Collect` | core | Stores named tensors for parity tests, which read them through a second service, `bt.ProbeLog` |
| `bt_host.ProbeTime`, `bt_wasm.ProbeTime` | host, wasm | Accumulate span durations from the host clock |

The PRD names `CpuHost`, `WasmHost`, `RngReplay`, and `RngLive` map to `Device.CpuHost`, `Device.WasmHost`, `Rng.Replay`, and `RngLive`.

### What Device does

Kernels are pure functions ([RFC-0004](RFC-0004-numerical-contract-and-kernels.md)). `Device` supplies the plan that parameterizes them and identifies the host. Keeping kernels outside the service means a device cannot change numerical results, which NUM-3 requires, and leaves one place to add an accelerated device after v0.1.

### Effect rows by module

| Code | `needs` |
|---|---|
| Shape operations, dtype conversion, tokenizer, config and header parsing | none |
| `bt.nn.functional` arithmetic and `Layer.forward` | `{ bt.Device, bt.Autograd }` |
| `forward_into` inference paths | `{ bt.Device }` |
| Model `step` and `prefill` | `{ bt.Device, bt.Probe }` |
| Checkpoint loading | `{ bt.HubIO }` |
| Sampling | `{ bt.Rng }` |
| `generate` | `{ bt.Device, bt.Rng, bt.Probe }` |

The rule for tokenizer purity: the bytes of `tokenizer.json` are read through `HubIO` by the loader, then parsed and used by functions with no `needs`.

### Zero-cost no_grad

An operation records only inside `if Autograd.enabled() { ... }`. Service calls are resolved at compile time, so with `NoGrad` installed the branch condition is a constant and the block, including the cloning of saved tensors, is removed. `bt.no_grad(f)` is unavailable, because a stored function cannot carry effects; the documented form is `provide { bt.Autograd.NoGrad } { ... }`.

### Lifecycle and concurrency

Stateful layers hold a `std.sync.Shared<std.sync.Mutex<T>>`, created when `provide` begins and dropped when it ends. v0.1 calls services from one thread. The mutex exists because layer operations cannot hold a mutable borrow.

### Failure modes

| Failure | Response |
|---|---|
| Function uses a service it does not declare | Compile error `service_wiring` |
| Root forgets to provide a service | Compile error `service_wiring` |
| Provided layer needs a service that nothing provides | Compile error `missing_provider` |
| `HubIO.read_at` returns fewer bytes than requested | Layers must fail with `ShortRead`; partial fills are not visible to callers |
| Entropy source unavailable | `RngLive` construction fails and the CLI exits with an I/O error |

## Alternatives Considered

- **Kernels as `Device` operations.** Closer to how PyTorch dispatches. Rejected for v0.1: both targets run the same kernels, and an open service would let a layer return different numbers.
- **Pass a context struct explicitly.** Works in any language. Rejected: it reproduces by hand what `needs` provides and loses compiler checking that a root supplied it.
- **Use `std.Log` for traces.** Exists upstream. Rejected for tensors: log fields are scalars and strings. Host diagnostics do use it ([Observability](../spec/05-observability.md)).

## Drawbacks

- `needs` clauses appear on most public functions and lengthen signatures.
- Each stateful layer pays for an uncontended mutex per operation. Sampling makes one such call per token.

## Migration / Rollout

Services and their core layers land before kernels. Host and wasm layers land with their packages.

## Testing Strategy

- Two runs under `Rng.Replay(s)` produce equal streams; the first eight values for seeds 0 and 1 are pinned.
- With `NoGrad`, an operation leaves the tape empty and performs the same number of heap allocations as the same code without its recording block.
- The symbols of a release program that calls layers and `functional` operations under `NoGrad` contain no function that builds or appends a tape entry. The same program under `Record` contains all of them.
- `HubIO.Mem` tests cover a missing file, a read ending exactly at end of file, and a read one byte past it.
- `tools/ci/effects.py` lists public signatures and compares their `needs` clauses with [the committed table](../effects.md).

## Open Questions

None.

## References

- PRD section 2 ("Effect-based execution"), FR 3.
- `anomalyco/blood` v0.0.28 `docs/guide/effects.md`.
