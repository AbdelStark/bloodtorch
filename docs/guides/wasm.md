# WebAssembly ABI

The `bloodtorch_wasm` module exposes generation through RFC-0015. JavaScript loads a checkpoint with three host imports, then pulls decoded text one token at a time. The worker and the page are separate issues.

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

The kernel exports `bt_fingerprint`, `bt_run_case`, and the tokenizer handles remain. `wasm/abi.json` lists every import and export.

## Timings

`bt_timings` writes [timings.v1](../schemas/timings.v1.json): prefill and decode counts and milliseconds, plus one entry per probe name.
