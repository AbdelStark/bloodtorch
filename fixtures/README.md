# Fixtures

Committed files that tests and CI read without the network. Model weights are not committed.

## Reference checkpoints

[`models.json`](models.json) pins the two v0.1 checkpoints by revision and the SHA-256 of each file the loader and the tokenizer suite need: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, and `model.safetensors`.

| Directory | Repository | Revision | License |
|---|---|---|---|
| `smollm2-135m-instruct` | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | Apache-2.0 |
| `qwen2.5-0.5b-instruct` | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache-2.0 |

[`headers/`](headers/) holds the safetensors header of each checkpoint, extracted from the pinned `model.safetensors`. SmolLM2 lists 272 tensors. Qwen2.5 lists 290.

[`corrupt/`](corrupt/) holds one malformed loader input per rule ST-1 to ST-7 and ST-9.

CI caches downloaded weights under `.cache/models`. The cache key is the digest of the repositories, revisions, and file hashes in `models.json`.

## Other directories

| Path | Content |
|---|---|
| [`ops/`](ops/) | PyTorch traces of tensor operations |
| [`grads/`](grads/) | PyTorch gradients of those operations |
| [`tiny/`](tiny/) | PyTorch traces of two-layer random models |
| [`tokenizer/`](tokenizer/) | Text suite and expected ids for both checkpoints |
| [`llm/`](llm/) | Checkpoint prompts, greedy ids, gaps, hidden states, and logits |
| [`lean/`](lean/) | Traces emitted by the Lean specification |
| [`manifest.json`](manifest.json) | Size and digest of every generated file |
| [`tolerances.json`](tolerances.json) | Comparison tolerances. T-HIDDEN and T-LOGIT are twice the observed checkpoint maxima recorded in RFC-0014 |
| [`pending.json`](pending.json) | Cases that fail until the library catches up |

[`tokenizer/suite.json`](tokenizer/suite.json) holds at least 400 strings. The categories are 20 scripts (`latin`, `greek`, `cyrillic`, `arabic`, `hebrew`, `devanagari`, `bengali`, `gurmukhi`, `gujarati`, `tamil`, `telugu`, `kannada`, `malayalam`, `thai`, `hangul`, `hiragana`, `katakana`, `han`, `georgian`, `armenian`), five programming languages (`python`, `javascript`, `rust`, `c`, `go`), emoji with joiners, combining marks, mixed newlines, long digit runs, leading and trailing spaces, embedded added tokens, and rendered chat conversations. Goldens are the ids from `tokenizers` 0.23.3. Chat texts are the strings `transformers` 5.27.1 `apply_chat_template` returns. The suite records Unicode 18.0.0. Equality is exact.

[`tokenizer/codepoints.json`](tokenizer/codepoints.json) lists the assigned Unicode 18.0.0 scalars, excluding surrogates, and the SHA-256 of the token ids for each scalar alone and between `a` and `b`, for both checkpoints. `bloodtorch-parity tokenizer --case codepoints` recomputes the Blood digest. The committed difference list is empty.

Regenerate with `uv run --directory tools python generate.py tokenizer`. Check with the same command and `--check`.

[`llm/suite.json`](llm/suite.json) holds eight chat-rendered prompts per checkpoint: English, code, Chinese, French, arithmetic, a list, a system message, and a 512-token context. The texts are fixed before the model runs. Each prompt stores the rendered text, the input ids, the greedy ids, the smallest top-two logit gap, and whether that gap admits the prompt. A prompt is admitted only when the gap is at least 0.01. A prompt that misses the gap stays in the file and is not replaced. Generation is CPU, `float32`, eager attention, `do_sample=False`, `repetition_penalty=1.0`, and `max_new_tokens=64`. An end-of-sequence id stops generation and is not stored. Hidden states and logits for the system prompt of each checkpoint live in the matching `.safetensors` file, at every RFC-0011 probe point.

Regenerate with `uv run --directory tools python generate.py llm`. Check with the same command and `--check`.

[`llm/protocol.json`](llm/protocol.json) holds the RFC-0016 prompt lengths 32, 128, and 512, taken as prefixes of the SmolLM2 context prompt, and the 64 greedy ids of the 128-token decode prompt.

Validate the tree with `uv run --directory tools python fixtures.py`.
