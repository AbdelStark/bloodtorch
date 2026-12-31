# Command line

`bloodtorch run` loads a local Llama or Qwen2 checkpoint, encodes a prompt, and writes generated text to standard output.

```sh
blood run --release bt.cli.main -- run <model> --prompt <text>
```

`<model>` is a directory that contains `config.json`, or `org/name` already present in the Hugging Face cache. `--prompt "-"` reads the prompt from standard input.

## Options

| Option | Meaning |
|---|---|
| `--system <text>` | System message. The chat format supplies the default |
| `--raw` | Encode the prompt without a chat template |
| `--max-new-tokens <n>` | Default 256 |
| `--max-seq <n>` | Default 2048, capped by the model |
| `--temperature <x>` | Default 0, which selects greedy decoding |
| `--top-p <x>` | Default 1.0. Requires `--temperature` above 0 |
| `--seed <n>` | Replay seed. The default is drawn from the system and reported on standard error |
| `--download` | Allow fetching missing files over HTTPS |
| `--revision <rev>` | Default: the cached commit, else `main`. Requires `--download` |
| `--stats` | [Metrics](#metrics) on standard error |
| `--json` | [Events](#events) on standard output instead of text |
| `--trace <file>` | [Probe tensors](#trace) of every position. The prompt can be reconstructed from them |

`--download` fetches the missing files of an `org/name` model into the Hugging Face cache. [Loading](loading.md#download) describes resuming, verification and the limits. A model that is already local still runs. With `--stats`, a line names each file as its download starts, and the load time includes the downloads.

Without `--raw`, the CLI reads `chat_template` from `tokenizer_config.json` and renders ChatML for SmolLM2 or Qwen2.5. An unknown or missing template is a load error. `--system` cannot be used with `--raw`.

## Output

Standard output holds only generated text. Errors, the drawn seed, and warnings go to standard error. When `generation_config.json` sets `repetition_penalty` to a value other than 1, the CLI writes one warning and ignores the field.

A closed output pipe ends the process with code 0. Generated text written to a terminal has control characters other than newline and tab replaced with U+FFFD. Piped output is unmodified.

Prompts, generated text and token ids never reach standard error. The home directory is shown as `~`. `BLOODTORCH_LOG=debug` adds the model directory, the files that are read and the number of tensors. Without `--download`, the command opens no connection. With it, it sends only the names of the model, revision and files.

## Metrics

`--stats` writes these after the text. The same values are in the `done` event. A duration is left out if it could not be measured.

| Metric | Meaning |
|---|---|
| `load_ms` | From the first read of a model file until the model and the tokenizer are ready |
| `prefill_ms`, `prefill_tokens` | From the start of the session until the first logits, and the number of prompt tokens |
| `time_to_first_token_ms` | From the start of the command until the first text is written |
| `decode_ms_per_token` | Median of the steps after the first. Needs at least 3 new tokens |
| `kv_bytes` | Size of the KV cache, for `--max-seq` positions |
| `peak_rss_bytes` | Peak memory of the process, from the operating system |

`--stats` also writes the total time of each part of the model, added up over the layers. `layers.*` contains `input_layernorm`, `self_attn` and `mlp`, so do not add them together. These lines are left out with `--trace`, because writing the tensors would be part of the time.

## Events

`--json` writes one JSON object per line. The schema is [`bloodtorch.events.v1`](../schemas/events.v1.json). Ignore fields that you do not know.

| `event` | Fields |
|---|---|
| `start` | `model`, `prompt_tokens`, `seed`, `sampling`, `max_new_tokens`, `max_seq` |
| `token` | `id`, `text`. The text is empty while a character is incomplete |
| `done` | `reason` (`eos`, `max_tokens` or `context_full`), `new_tokens`, and the metrics |
| `error` | `code`, `message`. The last line of a run that failed. An error in the options themselves, such as an unknown one, is only on standard error |

The text of a run is the `text` of every `token`, then the `text` of `done` if it is there.

## Trace

`--trace <file>` writes the tensor of every [probe point](../rfcs/RFC-0011-llama-qwen2-architecture.md#probe-points) in the format of the goldens, [`bloodtorch.trace.v1`](../schemas/trace.v1.json), with one case per position. The file is opened before the model loads, and an existing file is replaced. For SmolLM2-135M a position takes 0.8 MB, or 1.3 MB with its logits. The tensors of the prompt stay in memory until the prompt has run.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Generation finished, for any stop reason |
| 1 | Input or output failure, including a missing model |
| 2 | Usage error |
| 3 | Model rejected: `LoadError` other than I/O |
| 4 | Generation failed: `GenerateError`, `ModelError`, `CacheError`, `TokenizeError` |
| 101 | Runtime trap |

## Local run

From the repository root, after a checkpoint directory is on disk:

```sh
blood test cli --release
blood run --release bt.cli.main -- run <tiny-model> --raw --prompt x
```
