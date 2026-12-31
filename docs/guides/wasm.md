# WebAssembly ABI

The `bloodtorch_wasm` module exposes generation through RFC-0015. JavaScript loads a checkpoint with three host imports, then pulls decoded text one token at a time. `site/js/infer.mjs` is the dedicated worker that speaks the protocol below. The [playground](playground.md) is the page that drives it.

Build the module from `wasm/`:

```sh
blood build --target wasm32-unknown-unknown --emit cdylib -o bloodtorch.wasm --release
```

macOS needs Homebrew LLVM. See [development](../development.md). `node wasm/test/abi.mjs` builds the module, loads a tiny checkpoint through mocked imports, and checks the ABI.

## Imports

The module imports these functions from `"env"`:

| Import | Role |
|---|---|
| `bt_host_file_size(file_ptr, file_len) -> i64` | Size of a repository file, or `-1` when it is absent |
| `bt_host_file_read(file_ptr, file_len, at, dst_ptr, dst_len) -> i32` | Copies `dst_len` bytes at `at`, or returns `-1` |
| `bt_host_now_ms() -> f64` | Clock in milliseconds |

`file` is a bare UTF-8 name such as `config.json`. A short read is a load error.

Refresh typed views after `memory.grow`. Pass `u64` values as `BigInt`.

## Exports

`h` is a nonzero `std.hot` handle. Slice arguments are `(ptr, len)`. Allocate buffers with `blood_alloc` and free them with `blood_free`. Call `__wasm_call_ctors` once after instantiation when it is exported.

| Export | Result |
|---|---|
| `bt_abi_version() -> u32` | `1` |
| `bt_model_open(max_seq) -> u64` | Handle, or `0` on failure. `max_seq` `0` means 1,024, then the model cap |
| `bt_generate_begin(h, prompt, raw, max_new, temperature, top_p, seed) -> i32` | `0`, or a negative status. `prompt` is UTF-8. Temperature `0` selects greedy decoding. `raw` nonzero skips the chat template |
| `bt_generate_next(h, out) -> i32` | Bytes written, `0` when a token is still incomplete UTF-8, or a negative status |
| `bt_generate_end(h) -> i32` | Drops the session and keeps the model |
| `bt_timings(h, out) -> i32` | Writes `bloodtorch.timings.v1` JSON |
| `bt_last_error(out) -> i32` | Writes `{"code","message"}` for the last recorded error |
| `bt_model_close(h) -> i32` | Releases the model |
| `bt_tokenizer_open(json) -> u64` | Tokenizer handle, or `0` on failure |
| `bt_tokenizer_encode(h, text, ids) -> i32` | Token count, or a negative status |
| `bt_tokenizer_decode(h, ids, out) -> i32` | UTF-8 byte count, or a negative status |
| `bt_tokenizer_close(h) -> i32` | Releases the tokenizer |

`bt_generate_next` needs at least 256 bytes in `out`. A longer token returns `-11` and keeps the text for the next call.

| Status | Meaning |
|---|---|
| `>= 0` | Bytes written |
| `-1` | End of sequence |
| `-2` | Token limit |
| `-3` | Context full |
| `-10` | Invalid handle or wrong state |
| `-11` | Output buffer too small; nothing was consumed |
| `-12` | Error recorded; call `bt_last_error` |

A second call with the same handle while a call is in progress returns `-10`. A trap poisons the instance. Discard it.

The kernel exports `bt_fingerprint`, `bt_run_case`, and the tokenizer handles remain. `bt_run_linear` is for [the benchmark](../../bench/README.md). `wasm/abi.json` lists every import and export.

## Timings

`bt_timings` writes [timings.v1](../schemas/timings.v1.json): prefill and decode counts and milliseconds, plus one entry per probe name.

## Worker protocol

Messages carry `{ "v": 1, "type": ..., "id": ... }`.

| Direction | Type | Payload |
|---|---|---|
| to worker | `load` | `source`: `"hub"` or a list of `File` objects, or `{ name, bytes }` for Node tests; `maxSeq` |
| to worker | `generate` | `prompt`, `raw`, `maxNew`, `temperature`, `topP`, `seed` |
| to worker | `stop` | none; honored between tokens |
| to worker | `clear-cache` | none; removes every stored model file |
| from worker | `progress` | `phase`, `loaded`, `total` |
| from worker | `ready` | model name, load time |
| from worker | `token` | `text`, `elapsedMs` |
| from worker | `done` | `reason`, token counts, timings, seed |
| from worker | `error` | `code`, `message`, `recoverable` |

The worker checks WebAssembly SIMD before it loads a module. After each token it yields, so `stop` takes effect within one token. A missing `seed` is drawn with `crypto.getRandomValues` and returned on `done`. A trap discards the instance and reports a recoverable error. The next `load` starts a fresh instance.

`node --test site/test` builds the tiny model, runs the protocol, checks `stop`, and injects a trap. The Node tests pass each file as `{ name, bytes }`, because Node 22 clones a `File` as a nameless `Blob`. A browser worker still receives `File` objects. Chrome exposes `File.bytes()` as a method, so the worker treats only a typed array or `ArrayBuffer` as a byte payload.

## Storage

A `"hub"` load downloads the pinned SmolLM2-135M-Instruct files from `fixtures/models.json`. The worker streams each file into the origin private file system, resumes with a `Range` request, and checks SHA-256 before first use. Reads use `FileSystemSyncAccessHandle`. Local files stay as `File` objects and are read with `FileReaderSync` on slices. Files are never held whole in JavaScript.

If the browser has no origin private file system, or the quota is exceeded, the worker reports a recoverable error and asks for local files. A digest mismatch deletes the file. `clear-cache` removes every stored model file and replies with `done` and `reason` `"cleared"`.

`node site/test/storage.browser.mjs` runs the tiny model in headless Chrome through both sources. It also checks resume, a wrong digest, and a quota failure. `node site/test/playground.browser.mjs` drives the playground page against a tiny checkpoint on the same origin. `node site/test/engines.browser.mjs` repeats the tiny model in Chromium, Firefox, and WebKit.
