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
| T-HIDDEN | Hidden state after each layer of a checkpoint | max abs error <= 1e-4 * max abs reference | Initial value |
| T-LOGIT | Final logits of a checkpoint | absolute 1e-3 * max abs reference | Initial value |
| T-PROB | Top-p probabilities | absolute 1e-6 | Normalized quantities |
| T-EXACT | Optimized against reference kernel, native against wasm, token ids | equality | RFC-0004, RFC-0010, RFC-0012 |

RISK: T-HIDDEN and T-LOGIT are estimates made before any forward pass existed. Resolution: v0.1-M4 records the observed error per layer for both checkpoints and sets each budget to twice the observed maximum, in a pull request that shows the data. A budget may not be raised to make a kernel change pass.

### Greedy prompt admission

Token equality is only meaningful if the reference is not at a near tie. When generating a prompt's reference, the script records the smallest gap between the top two logits over all steps. A prompt enters the suite only if that gap is at least 0.01. If observed logit error in M4 exceeds a quarter of that gap, the threshold rises.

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

- **OQ-3.** Final values of T-HIDDEN and T-LOGIT. Owner: AbdelStark. Resolution: calibration issue in v0.1-M4.

## References

- PRD FR 7, FR 8, milestones M2 to M4.
- [Testing strategy](../spec/07-testing-strategy.md).
