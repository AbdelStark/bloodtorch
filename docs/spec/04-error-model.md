# 04 Error model

## Principles

- **ERR-1.** Bad input produces a typed failure. A trap means a defect in BloodTorch, the compiler, or a caller that broke a documented `requires`.
- **ERR-2.** An error carries the data needed to act on it: the operation and both shapes, or the file and tensor name. It never carries file contents or prompt text.
- **ERR-3.** A failed operation leaves its arguments valid. A failed load returns no model.
- **ERR-4.** Library code neither prints nor exits.
- **ERR-5.** Failures are not retried in the library. The only automatic recovery is resuming a download.

## Taxonomy

| Type | Raised by | Definition |
|---|---|---|
| `bt.TensorError` | Constructors, shape and arithmetic operations | [RFC-0003](../rfcs/RFC-0003-tensor-dtype-and-views.md#types) |
| `bt.autograd.AutogradError` | `backward` | [RFC-0006](../rfcs/RFC-0006-autograd-tape.md#types) |
| `bt.nn.ParamError` | `Module.assign` | [RFC-0007](../rfcs/RFC-0007-module-protocol.md#trait) |
| `bt.CacheError` | KV cache | [RFC-0008](../rfcs/RFC-0008-kv-cache-and-buffer-pool.md#kv-cache) |
| `bt.hub.LoadError` | Loader, configuration, tokenizer files, `HubIO` | [RFC-0009](../rfcs/RFC-0009-checkpoint-loading.md#types) |
| `bt.hub.TokenizeError` | Encode and decode | [RFC-0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md#interface) |
| `bt.models.llama.ModelError` | Model execution | [RFC-0011](../rfcs/RFC-0011-llama-qwen2-architecture.md#structure) |
| `bt.models.GenerateError` | Session setup | [RFC-0012](../rfcs/RFC-0012-generation-sampling-and-cli.md#interface) |

There is no umbrella error type. A function lists the types it can raise, and a caller matches on them. Adding a variant is a breaking change, because matches are exhaustive.

## Error codes

Each variant has a stable code of the form `<group>.<variant>` in lower snake case, such as `load.shape_mismatch` or `tensor.rank_mismatch`. Codes appear in JSON events, wasm errors, and documentation. The groups are `tensor`, `autograd`, `param`, `cache`, `load`, `tokenize`, `model`, and `generate`. Hosts add `io`, `usage`, and `internal`.

```text
fn code(e: LoadError) -> str        one function per error type, exhaustive over its variants
```

A test compares the complete code list with `docs/error-codes.md`, which explains each code and its remedy.

## Mapping at the boundaries

| Condition | CLI exit | Wasm |
|---|---|---|
| Success or any stop reason | 0 | Status >= 0, -1, -2, -3 |
| `LoadError.NotFound`, `Io`, `ShortRead`, `DigestMismatch` | 1 | -12, or handle 0 |
| Bad arguments | 2 | -10 or -11 |
| Any other `LoadError` | 3 | Handle 0 |
| `TokenizeError`, `GenerateError`, `ModelError`, `CacheError` | 4 | -12 |
| Trap | 101 | Exception; the worker replaces the instance |

## System responses

| Failure | Detected | Response | State afterwards |
|---|---|---|---|
| Truncated or corrupt checkpoint | Before data is read (ST rules) | `LoadError` | No model |
| Unsupported architecture or option | Configuration parsing | `UnsupportedConfig` with field and value | No model |
| Unknown tokenizer component | Tokenizer construction | `UnsupportedTokenizer` | No tokenizer |
| Prompt too long | Session setup | `ContextOverflow` | Nothing allocated |
| Cache full while decoding | `Session.next` | `Done(ContextFull)` | Session closable |
| Non-finite logits | After each step | `NonFiniteLogits` | Session closable; output so far stands |
| Download interrupted | Host layer | Retry with `Range`, at most three attempts, then `Io` | Partial file kept under its temporary name |
| Standard output closed | CLI | Quiet exit 0 | Session closed |
| Out of memory | Allocator | Trap; preceded by a size check for the two large allocations, weights and cache | Process or instance ends |

## Messages

One sentence that states what is wrong, followed by a remedy when one exists. Example:

```text
error[load.shape_mismatch]: model.layers.0.self_attn.k_proj.weight has shape [192, 576], expected [576, 576].
  Check num_key_value_heads in config.json.
```

Names taken from files are printed with control characters escaped, so a crafted name cannot alter a terminal.
