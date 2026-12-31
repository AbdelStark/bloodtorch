# Tools

Python programs that produce and check the files under `fixtures/`, and the scripts behind the CI gates (`ci/`). None of them ships with the library. `uv.lock` pins every package ([RFC-0014](../docs/rfcs/RFC-0014-golden-traces-and-differential-testing.md#generators)). Run the commands from the repository root.

| Command | Purpose |
|---|---|
| `uv run --directory tools python generate.py ops` | Regenerate `fixtures/ops/` with PyTorch and record it in the manifest |
| `uv run --directory tools python generate.py ops --check` | Compare the committed files with newly generated ones, and write nothing |
| `uv run --directory tools python generate.py grads` | Regenerate `fixtures/grads/` with PyTorch gradients and record it in the manifest |
| `uv run --directory tools python generate.py grads --check` | Compare the committed gradient files with newly generated ones, and write nothing |
| `uv run --directory tools python generate.py tiny` | Regenerate `fixtures/tiny/` with PyTorch tiny-model traces and record it in the manifest |
| `uv run --directory tools python generate.py tiny --check` | Compare the committed tiny-model files with newly generated ones, and write nothing |
| `uv run --directory tools python generate.py tokenizer` | Regenerate `fixtures/tokenizer/` from the pinned tokenizers and record it in the manifest |
| `uv run --directory tools python generate.py tokenizer --check` | Compare the committed tokenizer suite with newly generated ids, and write nothing |
| `uv run --directory tools python generate.py llm` | Regenerate `fixtures/llm/` from the pinned checkpoints and record it in the manifest |
| `uv run --directory tools python generate.py llm --check` | Compare the committed checkpoint goldens with newly generated ids, gaps, and tensors, and write nothing |
| `python3 tools/fetch_tokenizers.py` | Download the pinned `tokenizer.json` files into `.cache/models` |
| `python3 tools/fetch_models.py` | Download the pinned checkpoint files into `.cache/models` |
| `uv run --directory tools python fixtures.py` | Validate every fixture against its schema and digest |
| `uv run --directory tools python compare_traces.py <expected> <actual>` | Compare two directories of traces |
| `uv run --directory tools python snippets.py` | Compile the migration-guide Blood snippets, run the Python ones, and compare printed results |
| `uv run --directory tools python -m unittest discover tests` | Test the tools |

[spec/README.md](../spec/README.md) explains how to regenerate the Lean traces.

## Regenerating the operation goldens

1. Add or change a case in `generate.py`. Inputs are seeded by the operation and case name, so the other cases keep their values.
2. Run `generate.py ops`. It first compares every Lean trace with PyTorch and writes nothing if one differs by more than T-OP.
3. Review the difference. Each tensor is on one line, so unrelated lines must not change.
4. Open a pull request that contains no kernel change ([rules](../CONTRIBUTING.md#changing-what-a-kernel-computes)).

## Regenerating the gradient goldens

1. Add or change a case in `gradient_cases`. Inputs are seeded by `grads/{op}/{name}/{attempt}`.
2. Run `generate.py grads`. The generator redraws a case until PyTorch's own gradients meet T-FD against central differences at step 1e-3, with relative error floored at 1e-5.
3. Review the difference. Each tensor is on one line, so unrelated lines must not change.
4. Open a pull request that contains no kernel change ([rules](../CONTRIBUTING.md#changing-what-a-kernel-computes)).

## Regenerating the tiny-model goldens

1. Add or change a case in `tiny_cases`. Weights are seeded by the case name. Projection weights and biases, and an untied `lm_head`, are drawn from [-1/4, 1/4], so activations stay near one.
2. Run `generate.py tiny`. Each case stores the weights, the token ids, and every probe point of RFC-0011.
3. Review the difference. Each tensor is on one line, so unrelated lines must not change.
4. Keep the directory below 5 MB. Open a pull request that contains no kernel change ([rules](../CONTRIBUTING.md#changing-what-a-kernel-computes)).

## Regenerating the checkpoint goldens

1. The eight prompts live in `llm_suite.py`. Each is rendered with `apply_chat_template` and `add_generation_prompt=True`. The context prompt is padded until the rendered ids have length 512.
2. Run `generate.py llm`. It downloads the pinned checkpoint files into `.cache/models` if they are missing, and checks each digest against `fixtures/models.json`.
3. Review the difference. Each prompt is one object. The hidden-state tensors are the system prompt at every RFC-0011 probe point.
4. Keep the whole `fixtures/` tree below 50 MB. A prompt whose gap is below 0.01 stays in the suite and is marked not admitted.

## Regenerating the tokenizer suite

1. The suite texts live in `tokenizer_suite.py`. Goldens come from `tokenizers` 0.23.3 for both pinned checkpoints. Chat cases are the strings `apply_chat_template` returns for the pinned `tokenizer_config.json` files.
2. Run `generate.py tokenizer`. It downloads `tokenizer.json` and `tokenizer_config.json` into `.cache/models` if they are missing, and checks each digest against `fixtures/models.json`. It also downloads Unicode 18.0.0 `UnicodeData.txt` and writes `fixtures/tokenizer/codepoints.json`.
3. Review the difference. Each case is one object, so unrelated cases must not change.
4. Keep at least 400 strings, and keep every listed category present.

## Checking committed goldens

With `--check`, the bytes must be equal on the platform recorded in the files. On another platform the inputs must be equal and the outputs within 1e-6, or equal if they are half precision, because PyTorch chooses its vector code by processor. Gradient goldens on another platform are recomputed from the committed inputs, because a finite-difference retry can draw different values on another processor. Tiny-model goldens on another platform are recomputed from the committed weights, and the outputs must agree within 1e-5, the RFC-0011 bound for these models. Checkpoint goldens on another platform are recomputed from the committed input ids. The greedy ids must be equal, and the hidden states and logits must meet T-HIDDEN and T-LOGIT.

## Half precision

The goldens hold what PyTorch returns for operands of that dtype. `linear` and `rms_norm` are the exceptions: PyTorch refuses an `f32` input with a half-precision weight, so the weight is widened first, as BloodTorch does (NUM-5). A half-precision result is one rounding of an `f32` result, and near the middle between two values an error far below T-OP decides the outcome. The generator therefore draws new inputs until no result lies within 1e-6 of such a point.
