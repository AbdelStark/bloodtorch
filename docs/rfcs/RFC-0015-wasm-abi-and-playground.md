# RFC-0015: WebAssembly ABI and browser playground

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M5

## Summary

`bloodtorch.wasm` is a freestanding `wasm32-unknown-unknown` module with a small C-ABI surface and three host imports. It runs in a dedicated Web Worker, where file access is synchronous, so the same pull-based loader works unchanged. The playground runs SmolLM2-135M-Instruct in its original `bf16` format.

## Motivation

PRD section 2 requires a playground that runs compiled BloodTorch in a Web Worker, loads an open-weights model from browser storage or local disk, and shows per-layer timings with temperature and top-p controls. The module has no operating system, no threads, and no mutable globals, and Blood functions cannot await a promise.

## Goals

- The same core code as native, with identical token ids for equal seed and settings.
- Model bytes never pass through the main thread.
- No upload: prompts and local files stay in the browser.

## Non-Goals

- WebGPU, threads, WASI, Node as a product target, and compiling user code.
- Integer quantization. The PRD permits a "quantized/compact" model; v0.1 meets this with a compact one.

## Proposed Design

### Exports

All functions are synchronous. `h` is an opaque nonzero handle.

```blood
namespace bt_wasm

/// 1 for this RFC.
@export("bt_abi_version") pub fn bt_abi_version() -> u32

/// Loads the model through the host imports. Returns 0 on failure; see bt_last_error.
@export("bt_model_open") pub fn bt_model_open(max_seq: u32) -> u64 needs { HostIo }

/// Encodes and prefills. `prompt` is UTF-8. Zero temperature selects greedy.
@export("bt_generate_begin") pub fn bt_generate_begin(h: u64, prompt: [u8], raw: u32, max_new: u32, temperature: f32, top_p: f32, seed: u64) -> i32 needs { HostIo }

/// Produces one token. Returns bytes written to `out`, or a negative status.
@export("bt_generate_next") pub fn bt_generate_next(h: u64, mut out: [u8]) -> i32 needs { HostIo }

@export("bt_generate_end") pub fn bt_generate_end(h: u64) -> i32

/// Writes UTF-8 JSON, schema bloodtorch.timings.v1. Returns bytes written or a negative status.
@export("bt_timings") pub fn bt_timings(h: u64, mut out: [u8]) -> i32

/// Writes the last error as JSON with `code` and `message`.
@export("bt_last_error") pub fn bt_last_error(mut out: [u8]) -> i32

@export("bt_model_close") pub fn bt_model_close(h: u64) -> i32
```

| Status | Meaning |
|---|---|
| `>= 0` | Bytes written. 0 from `bt_generate_next` means a token was produced but its text is still incomplete |
| -1 | End-of-sequence token |
| -2 | Token limit reached |
| -3 | Context full |
| -10 | Invalid handle or wrong state |
| -11 | Output buffer too small; nothing was consumed |
| -12 | Error recorded; call `bt_last_error` |

The caller allocates buffers with the runtime's `blood_alloc` and frees them with `blood_free`. `bt_generate_next` requires `out` to hold at least 256 bytes. If a token's text is longer, it returns -11 and keeps the text for the next call.

### Imports

```blood
namespace bt_wasm

/// Module "env". `file` is a repository-relative name in UTF-8.
pub extern service HostIo {
    /// File size in bytes, or -1 when absent.
    fn file_size(file: [u8]) -> i64 = "bt_host_file_size"
    /// Copies exactly dst.len() bytes. Returns the count, or -1.
    fn file_read(file: [u8], at: u64, mut dst: [u8]) -> i32 = "bt_host_file_read"
    /// Milliseconds from performance.now().
    fn now_ms() -> f64 = "bt_host_now_ms"
}
```

A CI check compares the module's import and export lists with a committed list. An unexpected import fails the build.

### State

Handles come from `std.hot`, the upstream mechanism for state across exported calls. A handle owns the model, tokenizer, and optional generation session. Each call takes the state out, works, and puts it back, so a second call with the same handle during a call gets -10.

A probe confirmed the mechanism in WebAssembly: a linear value survives across calls behind a handle, an export that needs `HostIo` can install a layer built on it, and a closed or invented handle yields -10 rather than a trap ([evidence](../spec/11-feasibility-evidence.md)).

### Traps

A trap poisons the instance, as upstream documents. The worker catches the exception, reads the trap code through the exported `__blood_last_trap_ptr`, discards the instance, and reports an internal error with a reload button. It never calls into a poisoned instance.

### Worker protocol

Messages carry `{ "v": 1, "type": ..., "id": ... }`.

| Direction | Type | Payload |
|---|---|---|
| to worker | `load` | `source`: `"hub"` or a list of `File` objects; `maxSeq` |
| to worker | `generate` | `prompt`, `raw`, `maxNew`, `temperature`, `topP`, `seed` |
| to worker | `stop` | none; honored between tokens |
| to worker | `clear-cache` | none |
| from worker | `progress` | `phase`, `loaded`, `total` |
| from worker | `ready` | model name, load time |
| from worker | `token` | `text`, `elapsedMs` |
| from worker | `done` | `reason`, token counts, timings |
| from worker | `error` | `code`, `message`, `recoverable` |

After each token the worker yields to its event loop, so `stop` takes effect within one token.

### File access

| Source | Mechanism |
|---|---|
| Download | `fetch` streams into an Origin Private File System file; reads use `FileSystemSyncAccessHandle` |
| Local files | `FileReaderSync` on slices of the chosen `File` objects |
| No OPFS access | Explain, and offer the local file option |

Both read mechanisms are synchronous and available in dedicated workers. Downloads use the pinned revision from `fixtures/models.json`, resume with a `Range` request, and are verified by SHA-256 before first use. The Hugging Face endpoint was confirmed to allow cross-origin range requests.

The seed comes from `crypto.getRandomValues` unless the user sets it. The page displays the seed, so any run can be repeated.

### Memory

| Item | SmolLM2-135M-Instruct |
|---|---|
| Weights, `bf16` | 269.0 MB |
| KV cache at 1,024 positions | 47.2 MB |
| Tokenizer, scratch, module, and stack, estimated | 40 MB |

The default `maxSeq` is 1,024. The worker checks the sum against the 4 GiB address space and reports growth failure as `out-of-memory`. Files are never held whole in JavaScript.

### Page

Controls: model source, prompt, temperature, top-p, maximum tokens, seed, generate, stop, clear cache. Output: streamed text, tokens per second, and a table of time per layer. The first download requires a click and states its size. Generated text is inserted as text, never as HTML. Controls work from the keyboard, and streamed output is announced politely to assistive technology.

### Failure modes

| Failure | Response |
|---|---|
| Browser lacks SIMD128 | Detected before download with `WebAssembly.validate`; the page says so |
| Network failure mid-download | Partial file kept; retry resumes |
| Digest mismatch | File deleted; error shown |
| Storage quota exceeded | Partial file deleted; local file option offered |
| ABI version mismatch between script and module | Refuse to start; both are versioned in the file name to prevent it |

## Alternatives Considered

- **Copy the whole file into wasm memory before parsing.** Simple. Rejected: it needs the model's size twice.
- **Fetch ranges on demand with synchronous XMLHttpRequest.** Avoids storage. Rejected: synchronous requests are deprecated, and each visit would download again.
- **An asynchronous loader in the core.** Rejected: the core would need a state machine only for the browser.
- **Cache API for storage.** Named by the PRD as an option. Rejected as primary: its reads are asynchronous.
- **Build with Emscripten-style glue.** Rejected: the compiler does not produce it, and three imports need no framework.

## Drawbacks

- A 269 MB first download.
- One thread. The probe measured about a quarter of native kernel speed.

## Migration / Rollout

The kernel parity harness needs only the wasm build and lands in M2. The model ABI lands after M4, then the worker, then the page.

## Testing Strategy

- Node harness: load the tiny model through mocked imports, generate 16 tokens, compare ids with native.
- Import and export list check. Call each export with an invalid handle and in the wrong state.
- Buffer handling: `out` of 255 bytes, and a token whose text exceeds the buffer.
- Failure injection: short reads, a missing file, and a trap; the worker recovers by replacing the instance.
- Browser test in headless Chromium, Firefox, and WebKit with the tiny model through both sources.
- Nightly: the reference checkpoint in Chromium reproduces eight greedy tokens.

## Open Questions

- **OQ-4.** Does headless WebKit in CI support synchronous access handles well enough to gate? Owner: AbdelStark. Resolved: yes. On ubuntu-24.04, Playwright WebKit 27.2 loaded the tiny model through origin private storage and through local files, and the generated ids matched native. The test uses a persistent Playwright context; an ephemeral context refuses origin private storage.

## References

- PRD section 2, section 6, milestone M5.
- WHATWG File System Standard, "FileSystemSyncAccessHandle".
- `anomalyco/blood` v0.0.28 `docs/guide/ffi.md`, "WebAssembly".
