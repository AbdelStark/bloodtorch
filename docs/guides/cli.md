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
| `--revision <rev>` | Default `main`. Requires `--download` |

`--stats`, `--trace`, and `--json` are not implemented. `--download` allows a fetch when files are missing. The HTTPS host layer is not built, so a missing model with `--download` fails as an I/O error. A model that is already local still runs.

Without `--raw`, the CLI reads `chat_template` from `tokenizer_config.json` and renders ChatML for SmolLM2 or Qwen2.5. An unknown or missing template is a load error. `--system` cannot be used with `--raw`.

## Output

Standard output holds only generated text. Errors, the drawn seed, and warnings go to standard error. When `generation_config.json` sets `repetition_penalty` to a value other than 1, the CLI writes one warning and ignores the field.

A closed output pipe ends the process with code 0. Generated text written to a terminal has control characters other than newline and tab replaced with U+FFFD. Piped output is unmodified.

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
