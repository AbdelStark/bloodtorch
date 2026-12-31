# RFC-0014: Golden traces and differential testing

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M2

## Summary

Reference data from PyTorch, Hugging Face, and Lean is stored in one versioned format with exact bit patterns, provenance, and digests. A comparison tool applies tolerances from one committed table. Goldens change only through a dedicated pull request.

## Motivation

PRD FR 8 requires kernels to stay "within documented tolerance against both Lean 4 traces and PyTorch golden logits". The documentation must say which quantity, which norm, and which inputs, or the check can pass while the output is wrong.

## Goals

- Any golden can be regenerated from recorded inputs and versions.
- A failure names the operation, case, index, expected value, and actual value.
- Tolerances live in one file.

## Non-Goals

- Shipping Python in any product. The scripts are development tools.
- Goldens for arbitrary checkpoints.

## Proposed Design

### Trace format

One JSON document per file, UTF-8, schema `bloodtorch.trace.v1`:

```json
{
  "schema": "bloodtorch.trace.v1",
  "producer": { "name": "torch", "version": "2.16.0", "platform": "linux-x86_64" },
  "cases": [
    {
      "op": "softmax",
      "case": "row16",
      "attrs": { "dim": -1 },
      "inputs": [ { "name": "x", "dtype": "f32", "shape": [2, 16], "bits": ["3f800000"] } ],
      "outputs": [ { "name": "out", "dtype": "f32", "shape": [2, 16], "bits": ["3d800000"] } ]
    }
  ]
}
```

The example abbreviates `bits`. In a valid document its length equals the product of `shape`.

- **TR-1.** Values are IEEE 754 bit patterns in lowercase hexadecimal: 8 digits for `f32`, 4 for `f16` and `bf16`. Decimal text is not used, so no reader rounds.
- **TR-2.** `bits` is in row-major order.
- **TR-3.** Unknown top-level or case fields are an error. A changed meaning requires a new schema name.

Checkpoint-scale tensors use safetensors files with the same names and a JSON sidecar for provenance, because hexadecimal text would be about five times larger.

### Fixture tree

```text
fixtures/
  manifest.json           schema bloodtorch.fixtures.v1: path, bytes, sha256, producer, command
  tolerances.json         schema bloodtorch.tolerances.v1
  models.json             schema bloodtorch.models.v1: repo, revision, file digests
  ops/                    PyTorch traces, one file per operation
  grads/                  PyTorch gradients
  lean/                   traces from spec/
  tokenizer/              text suite and expected ids
  headers/                safetensors header JSON of the reference checkpoints
  corrupt/                malformed files for loader tests
  llm/                    prompts, expected ids, hidden states, logits
```

Total committed size stays below 50 MB. Model weights are never committed; CI downloads them by pinned revision, verifies the digest, and caches them.

### Tolerances

| Id | Quantity | Rule | Basis |
|---|---|---|---|
| T-OP | One operation against Lean or PyTorch | absolute 1e-5 | PRD FR 7 and FR 8. Inputs in [-1, 1], reduced dimension at most 64 |
| T-GRAD | Analytic gradient against PyTorch | absolute 1e-5 | PRD M2, same input limits |
| T-FD | Analytic gradient against central differences | relative 1e-2 | Truncation and rounding error at step 1e-3 in `f32` |
| T-HIDDEN | Hidden state after each layer of a checkpoint | max abs error <= 9.061320702197734e-5 * max abs reference | Twice the observed maximum |
| T-LOGIT | Final logits of a checkpoint | max abs error <= 2.9114570869098632e-5 * max abs reference | Twice the observed maximum |
| T-PROB | Top-p probabilities | absolute 1e-6 | Normalized quantities |
| T-EXACT | Optimized against reference kernel, native against wasm, token ids | equality | RFC-0004, RFC-0010, RFC-0012 |

T-HIDDEN and T-LOGIT started as estimates made before any forward pass existed. v0.1-M4 recorded the observed error at every RFC-0011 probe point for both checkpoints on darwin-arm64 with `bloodtorch-parity llm`. Relative error is the maximum absolute error divided by the maximum absolute reference. The largest hidden relative error is 4.530660351098867e-5 at `qwen2.5-0.5b-instruct` `layers.1.input_layernorm`. The largest logit relative error is 1.4557285434549316e-5 at `qwen2.5-0.5b-instruct` logits. Each budget is twice that maximum. A budget may not be raised to make a kernel change pass.

SmolLM2-135M-Instruct, system prompt:

| Probe | Max abs error | Max abs reference | Relative error |
|---|---|---|---|
| `embed` | 0 | 1.07812 | 0 |
| `layers.0.input_layernorm` | 1.19209e-07 | 1.31103 | 9.09278e-08 |
| `layers.0.self_attn` | 1.43051e-06 | 2.90336 | 4.92708e-07 |
| `layers.0.mlp` | 4.57764e-05 | 40.0774 | 1.1422e-06 |
| `layers.0` | 4.57764e-05 | 40.5481 | 1.12894e-06 |
| `layers.1.input_layernorm` | 5.24521e-06 | 5.30943 | 9.87904e-07 |
| `layers.1.self_attn` | 2.86102e-05 | 22.4728 | 1.2731e-06 |
| `layers.1.mlp` | 9.15527e-05 | 226.97 | 4.03369e-07 |
| `layers.1` | 0.00012207 | 269.864 | 4.52339e-07 |
| `layers.2.input_layernorm` | 1.90735e-06 | 4.42779 | 4.30768e-07 |
| `layers.2.self_attn` | 1.09673e-05 | 7.09019 | 1.54682e-06 |
| `layers.2.mlp` | 0.000671387 | 521.561 | 1.28726e-06 |
| `layers.2` | 0.000732422 | 790.467 | 9.26569e-07 |
| `layers.3.input_layernorm` | 6.4373e-06 | 4.72243 | 1.36313e-06 |
| `layers.3.self_attn` | 1.02818e-05 | 7.97822 | 1.28873e-06 |
| `layers.3.mlp` | 1.90735e-05 | 8.6911 | 2.1946e-06 |
| `layers.3` | 0.000732422 | 786.83 | 9.30852e-07 |
| `layers.4.input_layernorm` | 5.00679e-06 | 3.84137 | 1.30339e-06 |
| `layers.4.self_attn` | 9.05991e-06 | 3.43547 | 2.63717e-06 |
| `layers.4.mlp` | 1.43051e-05 | 8.67937 | 1.64817e-06 |
| `layers.4` | 0.000732422 | 782.721 | 9.35739e-07 |
| `layers.5.input_layernorm` | 4.76837e-06 | 4.43904 | 1.07419e-06 |
| `layers.5.self_attn` | 1.16825e-05 | 5.71925 | 2.04267e-06 |
| `layers.5.mlp` | 2.35438e-05 | 10.4037 | 2.26302e-06 |
| `layers.5` | 0.000732422 | 775.83 | 9.44049e-07 |
| `layers.6.input_layernorm` | 4.17233e-06 | 4.55658 | 9.1567e-07 |
| `layers.6.self_attn` | 1.54972e-05 | 8.36896 | 1.85175e-06 |
| `layers.6.mlp` | 1.96695e-05 | 6.21259 | 3.16607e-06 |
| `layers.6` | 0.000732422 | 768.178 | 9.53453e-07 |
| `layers.7.input_layernorm` | 4.64916e-06 | 5.02985 | 9.24315e-07 |
| `layers.7.self_attn` | 1.66893e-05 | 5.24092 | 3.18442e-06 |
| `layers.7.mlp` | 2.76566e-05 | 11.313 | 2.44468e-06 |
| `layers.7` | 0.000793457 | 756.04 | 1.04949e-06 |
| `layers.8.input_layernorm` | 4.29153e-06 | 5.66811 | 7.57137e-07 |
| `layers.8.self_attn` | 1.62125e-05 | 7.99026 | 2.02903e-06 |
| `layers.8.mlp` | 9.15527e-05 | 126.343 | 7.24636e-07 |
| `layers.8` | 0.000793457 | 628.726 | 1.26201e-06 |
| `layers.9.input_layernorm` | 3.93391e-06 | 5.11802 | 7.68638e-07 |
| `layers.9.self_attn` | 1.31726e-05 | 4.22492 | 3.11784e-06 |
| `layers.9.mlp` | 0.0001297 | 563.914 | 2.29999e-07 |
| `layers.9` | 0.000915527 | 125.778 | 7.27893e-06 |
| `layers.10.input_layernorm` | 2.31266e-05 | 5.34047 | 4.33044e-06 |
| `layers.10.self_attn` | 9.63211e-05 | 14.1223 | 6.8205e-06 |
| `layers.10.mlp` | 0.000816345 | 55.1951 | 1.47902e-05 |
| `layers.10` | 0.000148773 | 109.678 | 1.35645e-06 |
| `layers.11.input_layernorm` | 4.52995e-06 | 3.90915 | 1.15881e-06 |
| `layers.11.self_attn` | 6.67572e-05 | 21.9876 | 3.03613e-06 |
| `layers.11.mlp` | 0.0292969 | 25937.4 | 1.12952e-06 |
| `layers.11` | 0.0292969 | 25982 | 1.12758e-06 |
| `layers.12.input_layernorm` | 7.62939e-06 | 8.51554 | 8.95938e-07 |
| `layers.12.self_attn` | 3.55244e-05 | 8.60608 | 4.12782e-06 |
| `layers.12.mlp` | 3.24249e-05 | 8.05583 | 4.02502e-06 |
| `layers.12` | 0.0292969 | 25971.9 | 1.12802e-06 |
| `layers.13.input_layernorm` | 5.24521e-06 | 7.29691 | 7.18826e-07 |
| `layers.13.self_attn` | 3.05176e-05 | 11.8625 | 2.57261e-06 |
| `layers.13.mlp` | 7.82013e-05 | 25.702 | 3.04261e-06 |
| `layers.13` | 0.0292969 | 25958 | 1.12863e-06 |
| `layers.14.input_layernorm` | 5.24521e-06 | 6.92073 | 7.57898e-07 |
| `layers.14.self_attn` | 2.96831e-05 | 11.61 | 2.55669e-06 |
| `layers.14.mlp` | 9.53674e-05 | 24.4666 | 3.89786e-06 |
| `layers.14` | 0.0292969 | 25944.2 | 1.12923e-06 |
| `layers.15.input_layernorm` | 4.91738e-06 | 6.1914 | 7.94229e-07 |
| `layers.15.self_attn` | 3.24249e-05 | 19.0852 | 1.69895e-06 |
| `layers.15.mlp` | 6.67572e-05 | 25.5753 | 2.61023e-06 |
| `layers.15` | 0.0292969 | 25926.5 | 1.13e-06 |
| `layers.16.input_layernorm` | 5.03659e-06 | 6.89286 | 7.30697e-07 |
| `layers.16.self_attn` | 3.11136e-05 | 14.9888 | 2.07579e-06 |
| `layers.16.mlp` | 5.91278e-05 | 20.9012 | 2.82892e-06 |
| `layers.16` | 0.0292969 | 25910.9 | 1.13068e-06 |
| `layers.17.input_layernorm` | 5.84126e-06 | 7.64344 | 7.64219e-07 |
| `layers.17.self_attn` | 7.62939e-05 | 14.1895 | 5.3768e-06 |
| `layers.17.mlp` | 6.12736e-05 | 24.1134 | 2.54106e-06 |
| `layers.17` | 0.0292969 | 25896.2 | 1.13132e-06 |
| `layers.18.input_layernorm` | 7.15256e-06 | 7.14279 | 1.00137e-06 |
| `layers.18.self_attn` | 4.55379e-05 | 12.968 | 3.51155e-06 |
| `layers.18.mlp` | 7.15256e-05 | 38.8955 | 1.83891e-06 |
| `layers.18` | 0.0292969 | 25887.7 | 1.13169e-06 |
| `layers.19.input_layernorm` | 6.02007e-06 | 7.63293 | 7.88697e-07 |
| `layers.19.self_attn` | 7.82013e-05 | 17.5831 | 4.44753e-06 |
| `layers.19.mlp` | 7.27177e-05 | 47.7541 | 1.52275e-06 |
| `layers.19` | 0.0292969 | 25880.1 | 1.13202e-06 |
| `layers.20.input_layernorm` | 7.7486e-06 | 5.73824 | 1.35035e-06 |
| `layers.20.self_attn` | 4.81606e-05 | 18.2428 | 2.63997e-06 |
| `layers.20.mlp` | 9.63211e-05 | 35.6065 | 2.70516e-06 |
| `layers.20` | 0.0292969 | 25878.1 | 1.13211e-06 |
| `layers.21.input_layernorm` | 8.46386e-06 | 5.84436 | 1.44821e-06 |
| `layers.21.self_attn` | 4.43459e-05 | 14.1284 | 3.13877e-06 |
| `layers.21.mlp` | 0.000104904 | 35.1653 | 2.98317e-06 |
| `layers.21` | 0.0292969 | 25886.8 | 1.13173e-06 |
| `layers.22.input_layernorm` | 7.7486e-06 | 5.61589 | 1.37976e-06 |
| `layers.22.self_attn` | 4.14848e-05 | 11.4978 | 3.60806e-06 |
| `layers.22.mlp` | 0.000121117 | 48.4655 | 2.49903e-06 |
| `layers.22` | 0.0292969 | 25882.1 | 1.13194e-06 |
| `layers.23.input_layernorm` | 1.06096e-05 | 5.10206 | 2.07948e-06 |
| `layers.23.self_attn` | 0.000120163 | 22.2319 | 5.40498e-06 |
| `layers.23.mlp` | 0.000205994 | 87.3933 | 2.35709e-06 |
| `layers.23` | 0.0292969 | 25881.9 | 1.13194e-06 |
| `layers.24.input_layernorm` | 1.52588e-05 | 5.31716 | 2.86973e-06 |
| `layers.24.self_attn` | 6.10352e-05 | 180.613 | 3.37932e-07 |
| `layers.24.mlp` | 0.000172853 | 54.9776 | 3.14407e-06 |
| `layers.24` | 0.0292969 | 25843.3 | 1.13364e-06 |
| `layers.25.input_layernorm` | 1.97887e-05 | 6.17866 | 3.20276e-06 |
| `layers.25.self_attn` | 7.24792e-05 | 27.922 | 2.59577e-06 |
| `layers.25.mlp` | 9.91821e-05 | 45.0831 | 2.19999e-06 |
| `layers.25` | 0.0292969 | 25845 | 1.13356e-06 |
| `layers.26.input_layernorm` | 1.85966e-05 | 5.95728 | 3.12167e-06 |
| `layers.26.self_attn` | 7.15256e-05 | 18.2293 | 3.92366e-06 |
| `layers.26.mlp` | 0.000201941 | 50.89 | 3.96818e-06 |
| `layers.26` | 0.0292969 | 25837.6 | 1.13389e-06 |
| `layers.27.input_layernorm` | 2.12193e-05 | 6.72562 | 3.15499e-06 |
| `layers.27.self_attn` | 0.000213623 | 83.6011 | 2.55527e-06 |
| `layers.27.mlp` | 0.000289917 | 179.605 | 1.61419e-06 |
| `layers.27` | 0.0292969 | 25640.1 | 1.14262e-06 |
| `layers.28.input_layernorm` | 1.44243e-05 | 5.93293 | 2.43123e-06 |
| `layers.28.self_attn` | 7.22408e-05 | 55.1245 | 1.3105e-06 |
| `layers.28.mlp` | 0.00976562 | 15514 | 6.29471e-07 |
| `layers.28` | 0.0195312 | 10070.9 | 1.93937e-06 |
| `layers.29.input_layernorm` | 1.30534e-05 | 7.40642 | 1.76245e-06 |
| `layers.29.self_attn` | 0.000151634 | 41.0953 | 3.68981e-06 |
| `layers.29.mlp` | 0.00390625 | 5638.38 | 6.92797e-07 |
| `layers.29` | 0.015625 | 4428.85 | 3.52801e-06 |
| `norm` | 0.000122488 | 47.5372 | 2.57667e-06 |
| `logits` | 0.000177383 | 39.9898 | 4.43572e-06 |

Qwen2.5-0.5B-Instruct, system prompt:

| Probe | Max abs error | Max abs reference | Relative error |
|---|---|---|---|
| `embed` | 0 | 0.0668945 | 0 |
| `layers.0.input_layernorm` | 2.38419e-07 | 2.06658 | 1.15369e-07 |
| `layers.0.self_attn` | 3.9041e-06 | 0.491047 | 7.95057e-06 |
| `layers.0.mlp` | 7.16448e-05 | 3.03538 | 2.36032e-05 |
| `layers.0` | 7.10487e-05 | 3.01502 | 2.3565e-05 |
| `layers.1.input_layernorm` | 0.000617027 | 13.6189 | 4.53066e-05 |
| `layers.1.self_attn` | 1.96695e-05 | 1.48573 | 1.3239e-05 |
| `layers.1.mlp` | 2.80142e-05 | 3.48317 | 8.04273e-06 |
| `layers.1` | 6.98566e-05 | 6.77685 | 1.03081e-05 |
| `layers.2.input_layernorm` | 0.000343323 | 24.395 | 1.40735e-05 |
| `layers.2.self_attn` | 2.49147e-05 | 2.22431 | 1.12011e-05 |
| `layers.2.mlp` | 0.00164795 | 820.444 | 2.00861e-06 |
| `layers.2` | 0.00170898 | 827.343 | 2.06563e-06 |
| `layers.3.input_layernorm` | 0.000338554 | 29.1868 | 1.15996e-05 |
| `layers.3.self_attn` | 1.66744e-05 | 0.902944 | 1.84667e-05 |
| `layers.3.mlp` | 0.000118256 | 846.34 | 1.39726e-07 |
| `layers.3` | 0.00158691 | 1673.68 | 9.4816e-07 |
| `layers.4.input_layernorm` | 0.000245094 | 37.3709 | 6.55842e-06 |
| `layers.4.self_attn` | 2.26051e-05 | 1.78351 | 1.26745e-05 |
| `layers.4.mlp` | 4.18425e-05 | 3.58494 | 1.16717e-05 |
| `layers.4` | 0.00158691 | 1675.34 | 9.47219e-07 |
| `layers.5.input_layernorm` | 0.000227928 | 30.4494 | 7.48548e-06 |
| `layers.5.self_attn` | 4.36455e-05 | 2.52294 | 1.72994e-05 |
| `layers.5.mlp` | 6.10352e-05 | 26.1372 | 2.33519e-06 |
| `layers.5` | 0.00158691 | 1700.95 | 9.32959e-07 |
| `layers.6.input_layernorm` | 0.000233054 | 46.8277 | 4.97685e-06 |
| `layers.6.self_attn` | 2.61664e-05 | 1.64605 | 1.58965e-05 |
| `layers.6.mlp` | 2.83718e-05 | 3.61712 | 7.84375e-06 |
| `layers.6` | 0.00158691 | 1701.48 | 9.3267e-07 |
| `layers.7.input_layernorm` | 0.000274658 | 33.9326 | 8.09423e-06 |
| `layers.7.self_attn` | 3.64184e-05 | 1.19115 | 3.05743e-05 |
| `layers.7.mlp` | 4.15444e-05 | 1.38406 | 3.00163e-05 |
| `layers.7` | 0.00158691 | 1701.88 | 9.32448e-07 |
| `layers.8.input_layernorm` | 0.000171185 | 38.7529 | 4.41733e-06 |
| `layers.8.self_attn` | 2.07424e-05 | 2.0741 | 1.00007e-05 |
| `layers.8.mlp` | 4.8399e-05 | 2.69079 | 1.79869e-05 |
| `layers.8` | 0.00158691 | 1702.51 | 9.32104e-07 |
| `layers.9.input_layernorm` | 0.000216484 | 30.8665 | 7.01355e-06 |
| `layers.9.self_attn` | 1.44839e-05 | 1.82055 | 7.95582e-06 |
| `layers.9.mlp` | 2.70605e-05 | 4.70998 | 5.74535e-06 |
| `layers.9` | 0.00158691 | 1702.99 | 9.3184e-07 |
| `layers.10.input_layernorm` | 0.000137329 | 32.7575 | 4.19229e-06 |
| `layers.10.self_attn` | 2.39611e-05 | 3.50591 | 6.83447e-06 |
| `layers.10.mlp` | 3.77297e-05 | 3.41769 | 1.10395e-05 |
| `layers.10` | 0.00158691 | 1704.26 | 9.31144e-07 |
| `layers.11.input_layernorm` | 0.000227928 | 33.08 | 6.89022e-06 |
| `layers.11.self_attn` | 2.49147e-05 | 1.98519 | 1.25503e-05 |
| `layers.11.mlp` | 3.57628e-05 | 2.64956 | 1.34976e-05 |
| `layers.11` | 0.00158691 | 1705.23 | 9.30615e-07 |
| `layers.12.input_layernorm` | 0.000104785 | 39.2202 | 2.67171e-06 |
| `layers.12.self_attn` | 1.15782e-05 | 2.11871 | 5.46474e-06 |
| `layers.12.mlp` | 2.37226e-05 | 3.24622 | 7.30778e-06 |
| `layers.12` | 0.00158691 | 1706.19 | 9.30095e-07 |
| `layers.13.input_layernorm` | 0.000122547 | 32.9917 | 3.71448e-06 |
| `layers.13.self_attn` | 1.62125e-05 | 2.47844 | 6.5414e-06 |
| `layers.13.mlp` | 2.40803e-05 | 3.61936 | 6.65319e-06 |
| `layers.13` | 0.00158691 | 1706.7 | 9.29815e-07 |
| `layers.14.input_layernorm` | 0.000104904 | 38.5317 | 2.72254e-06 |
| `layers.14.self_attn` | 2.77162e-05 | 2.95159 | 9.39024e-06 |
| `layers.14.mlp` | 2.79844e-05 | 3.52592 | 7.93676e-06 |
| `layers.14` | 0.00158691 | 1707.85 | 9.29186e-07 |
| `layers.15.input_layernorm` | 0.000136137 | 41.3026 | 3.29609e-06 |
| `layers.15.self_attn` | 1.18762e-05 | 1.89488 | 6.26755e-06 |
| `layers.15.mlp` | 6.31809e-05 | 3.54191 | 1.78381e-05 |
| `layers.15` | 0.00158691 | 1709.78 | 9.28141e-07 |
| `layers.16.input_layernorm` | 0.00018692 | 39.0004 | 4.79277e-06 |
| `layers.16.self_attn` | 3.08156e-05 | 3.97146 | 7.75926e-06 |
| `layers.16.mlp` | 3.19481e-05 | 6.07745 | 5.25683e-06 |
| `layers.16` | 0.00158691 | 1709.89 | 9.28078e-07 |
| `layers.17.input_layernorm` | 0.000264168 | 26.7704 | 9.86789e-06 |
| `layers.17.self_attn` | 4.36306e-05 | 4.50428 | 9.68647e-06 |
| `layers.17.mlp` | 8.51154e-05 | 9.26873 | 9.18307e-06 |
| `layers.17` | 0.00158691 | 1710.27 | 9.27871e-07 |
| `layers.18.input_layernorm` | 0.000285149 | 31.6213 | 9.01761e-06 |
| `layers.18.self_attn` | 3.76701e-05 | 2.79229 | 1.34908e-05 |
| `layers.18.mlp` | 4.76763e-05 | 7.70953 | 6.18407e-06 |
| `layers.18` | 0.00158691 | 1709.65 | 9.2821e-07 |
| `layers.19.input_layernorm` | 0.000267982 | 31.3944 | 8.536e-06 |
| `layers.19.self_attn` | 2.71425e-05 | 2.39896 | 1.13143e-05 |
| `layers.19.mlp` | 7.60257e-05 | 8.51623 | 8.92715e-06 |
| `layers.19` | 0.00158691 | 1707.5 | 9.29377e-07 |
| `layers.20.input_layernorm` | 0.000289917 | 39.2485 | 7.3867e-06 |
| `layers.20.self_attn` | 2.50787e-05 | 4.23466 | 5.92224e-06 |
| `layers.20.mlp` | 0.000192642 | 11.464 | 1.68041e-05 |
| `layers.20` | 0.00170898 | 1703.69 | 1.00311e-06 |
| `layers.21.input_layernorm` | 0.00028801 | 45.2218 | 6.36882e-06 |
| `layers.21.self_attn` | 0.000108719 | 9.90708 | 1.09739e-05 |
| `layers.21.mlp` | 0.000976562 | 1652.82 | 5.90848e-07 |
| `layers.21` | 0.000732422 | 70.2889 | 1.04202e-05 |
| `layers.22.input_layernorm` | 0.000329018 | 49.8235 | 6.60366e-06 |
| `layers.22.self_attn` | 6.34193e-05 | 1.90715 | 3.32535e-05 |
| `layers.22.mlp` | 0.000444412 | 21.483 | 2.06867e-05 |
| `layers.22` | 0.000272751 | 69.0419 | 3.95051e-06 |
| `layers.23.input_layernorm` | 0.000348806 | 39.5203 | 8.82602e-06 |
| `layers.23.self_attn` | 0.000270844 | 16.3897 | 1.65253e-05 |
| `layers.23.mlp` | 0.000305176 | 57.695 | 5.28947e-06 |
| `layers.23` | 0.000389576 | 34.1197 | 1.14179e-05 |
| `norm` | 0.00304413 | 197.709 | 1.5397e-05 |
| `logits` | 0.000442743 | 30.4139 | 1.45573e-05 |

### Greedy prompt admission

Token equality is only meaningful if the reference is not at a near tie. When generating a prompt's reference, the script records the smallest gap between the top two logits over all steps. A prompt enters the suite only if that gap is at least 0.01. If observed logit error in M4 exceeds a quarter of that gap, the threshold rises. The largest observed logit error is 0.00044274330139160156, below a quarter of 0.01, so the threshold stays 0.01.

### Generators

Python 3.12 or later, managed with a committed `uv.lock`:

| Package | Version | Purpose |
|---|---|---|
| `torch` | 2.16.0 | Operation, gradient, and model references |
| `transformers` | 5.27.1 | Model references and chat templates |
| `tokenizers` | 0.23.3 | Token ids. `transformers` 5.27.1 does not accept 1.x |
| `safetensors` | 0.8.0 | Fixture files |
| `numpy` | 2.6.0 | Required by the above |

Exact pins, because goldens record the producer and must be reproducible. Generation runs on CPU, single-threaded, in `float32`, with deterministic algorithms enabled and `attn_implementation="eager"`. `trust_remote_code` is never enabled.

### Comparison

```text
bloodtorch-parity ops|grads|lean|tokenizer|llm [--case <name>] [--report <file>]
```

This is a program in the `bench` package that reads fixtures and runs the library. For each output it reports maximum absolute error, its index, both values as decimal and hexadecimal, and pass or fail. The index is a position in row-major order. The exit code is 0 only if every case passes or is [pending](RFC-0017-ci-gates-isolation-and-site.md#isolation-rules), and at least one case ran. Conversions and broadcast shapes use T-EXACT, the other operations T-OP. NaN equals NaN; infinities must match in sign. `llm` compares the tiny models with T-OP, then the pinned checkpoints: hidden states with T-HIDDEN, logits with T-LOGIT, and greedy ids exactly.

The same suites run in WebAssembly. `bench/parity_wasm` compiles them into a module for tests, and the `wasm` gate runs `grads`, `lean` and the tiny models in Node. The published module has no autograd and no comparison code, so the gate runs its operations and its tokenizer through its own exports.

### Failure modes

| Failure | Response |
|---|---|
| Fixture digest differs from the manifest | Stop before comparing |
| Unknown schema or field | Stop with the file name |
| Zero cases selected | Exit 2, so a wrong filter cannot pass |
| The library lacks the operation of a case | The case fails, unless it is pending |
| Reference and Lean disagree beyond T-OP | Fail when goldens are generated, before Blood is involved |

## Alternatives Considered

- **Run PyTorch during CI and compare live.** Avoids stored files. Rejected: a dependency or CPU change could move the reference silently, and library tests would need Python.
- **NumPy `.npy` files for operations.** Compact and standard. Rejected: diffs are unreadable in review, and it needs another parser in the core.
- **Relative tolerance everywhere.** Rejected: the PRD specifies absolute 1e-5, and relative error is meaningless near zero.

## Drawbacks

- Goldens reflect one PyTorch version on one platform.
- Hexadecimal JSON is larger than binary.

## Migration / Rollout

The format, manifest, and comparison tool land with the first operation. Schema changes use a new name, and the reader supports one version at a time.

## Testing Strategy

- Mutation: flipping one bit of one expected value by more than the tolerance fails the comparison and names the index.
- An empty selection exits 2. A corrupted digest stops the run.
- Regenerating all goldens in the pinned environment on the recorded platform reproduces the committed digests.
- Lean and PyTorch traces for the same operations and inputs agree within T-OP.

## Open Questions

- **OQ-3.** Final values of T-HIDDEN and T-LOGIT. Owner: AbdelStark. Resolved: T-HIDDEN is 9.061320702197734e-5 and T-LOGIT is 2.9114570869098632e-5, twice the observed maxima on darwin-arm64.

## References

- PRD FR 7, FR 8, milestones M2 to M4.
- [Testing strategy](../spec/07-testing-strategy.md).
