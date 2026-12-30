# 10 Glossary

| Term | Meaning |
|---|---|
| Added token | A string in `tokenizer.json` matched before BPE, such as `<\|im_start\|>` |
| Bit parity | Equality of IEEE 754 bit patterns, with all NaNs treated as equal |
| BPE | Byte-pair encoding: repeated merging of adjacent symbol pairs by rank |
| Causal mask | The rule that position `i` attends only to positions `j <= i` |
| Core | The package `bloodtorch` in `lib/`, which has no host access |
| Decode | Generating one token at a time after prefill |
| Fixture | A committed test input or expected output |
| Gate | A named CI job whose failure blocks merging |
| Golden | A fixture produced by a reference implementation |
| GQA | Grouped-query attention: several query heads share one key and value head |
| Greedy | Selecting the largest logit with no logit processor |
| Host | A program that supplies layers: the CLI, the benchmark program, or the browser worker |
| KV cache | Stored keys and values of earlier positions |
| Lane | One of the 16 accumulators of rule NUM-1 |
| Layer (Blood) | An implementation of a service, installed with `provide` |
| Layer (model) | One decoder block, or an `nn` struct such as `Linear` |
| Layout | Dimensions, strides, and offset that map an index to a buffer position |
| Linear type | A type whose values must be consumed exactly once |
| Pin | An exact version or digest recorded in the repository |
| Position | Index of a token in the sequence, starting at 0 |
| Prefill | Processing the prompt before the first generated token |
| Probe | The service that receives traces and timings |
| Reference checkpoint | One of the two models named in [00](00-overview.md#scope-of-v01) |
| Reference kernel | The simple implementation that defines correct bits |
| Root | The function that installs layers: `main`, a test, or a wasm export |
| Service | A Blood interface whose operations are effects |
| Session | The linear value that owns one generation's cache and buffers |
| Split-half RoPE | Rotary embedding that pairs element `j` with `j + d/2` |
| Tape | The list of recorded operations used by `backward` |
| Tied embeddings | Using the token embedding matrix as the output projection |
| Trace | Named tensors in the `bloodtorch.trace.v1` format |
| Trap | A run-time stop caused by a failed check |
| View | A borrowed tensor with its own layout |

The word "layer" has two meanings. Text in this corpus writes "decoder layer" or "`nn` layer" for the model sense where the context does not decide.
