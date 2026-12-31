# 05 Observability

The library reports through two channels: values it returns, and the `Probe` service. It does not log. Hosts decide what to show.

## Probe

[RFC-0005](../rfcs/RFC-0005-services-as-effects.md#services) defines the service. It has two uses:

| Use | Layer | Output |
|---|---|---|
| Layer traces | `Probe.Collect` | Named tensors at the points listed in [RFC-0011](../rfcs/RFC-0011-llama-qwen2-architecture.md#probe-points) |
| Timings | `ProbeTime` in host and wasm packages | Call count and total time per name |

- **OBS-1.** Installing a probe does not change any computed value.
- **OBS-2.** With `Probe.Off`, probe calls compile to nothing. The steady-state allocation test runs with it installed.
- **OBS-3.** `begin` and `end` calls nest and balance on every path, including failure. `ProbeTime` traps on imbalance in tests.

## Metrics

| Name | Unit | Definition |
|---|---|---|
| `load_ms` | ms | From the first `HubIO` call to a ready model and tokenizer |
| `prefill_ms`, `prefill_tokens` | ms, count | From the start of `Session.open` until the first logits |
| `time_to_first_token_ms` | ms | From process or request start until the first text |
| `decode_ms_per_token` | ms | Median of the `Session.next` calls after the first that run the model. The call that reaches a limit only selects a token |
| `kv_bytes` | bytes | `KvCache.bytes` |
| `peak_rss_bytes` | bytes | From the operating system; native only |
| `wasm_memory_bytes` | bytes | Linear memory size; browser only |

The CLI prints these with `--stats`, includes them in the `done` event, and the playground displays them. Definitions are shared with [RFC-0016](../rfcs/RFC-0016-benchmark-harness.md), so an interactive number and a benchmark number mean the same thing.

## Host diagnostics

The CLI writes diagnostics to standard error through `std.Log`. Standard output carries only generated text or JSON events.

| Level | Used for |
|---|---|
| `error` | The failure that ends the run |
| `warn` | Ignored generation defaults, unaudited download, unverified digest |
| `info` | Shown with `--stats`: metrics, and the time of each part of the model |
| `debug` | Shown with `BLOODTORCH_LOG=debug`: files resolved, shards, tensor counts |

A drawn seed is always written, without a level: the run cannot be repeated without it.

## Redaction

- **OBS-4.** Prompts, generated text, and token ids never appear in diagnostics at any level. They appear only in standard output, in a file named by `--trace`, or on the page.
- **OBS-5.** The home directory is replaced with `~` in displayed paths, and in the message of an `error` event.
- **OBS-6.** Nothing is sent over the network except requests for model files. There is no telemetry in the CLI or on the site.

`--trace` writes hidden states, from which a prompt could be reconstructed. The help text says so.

## Failure modes

| Failure | Response |
|---|---|
| Trace file cannot be written | `io` error, exit 1, checked before the model loads |
| Clock goes backwards or is unavailable | Duration recorded as absent, not zero |
| Generation fails with `--trace` | The file is a valid document with every tensor from before the failure. It is empty if the model did not run |
| Standard error closed | Diagnostics dropped; generation continues |

## Tests

- Greedy ids are equal with `Probe.Off`, `Collect`, and `ProbeTime`.
- A marker string placed in a prompt does not occur in standard error at `debug`, in success or in any induced failure.
- Every metric in the table appears in the `done` event for a native run.
