# RFC-0016: Benchmark harness and snapshot schema

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M5

## Summary

One program measures prefill, decode, kernels, memory, loading, encoding, and bundle size under a fixed protocol and writes a versioned JSON snapshot that records the machine. Correctness and bundle size are gates. Timing differences on shared runners are warnings.

## Motivation

PRD FR 9 requires "versioned JSON with fixed prompt lengths, warmup steps, and iteration counts". PRD section 6 notes that hosted runners fluctuate and asks for hardware metadata, median, and interquartile range.

## Goals

- Two snapshots are comparable, or the tool says why not.
- No number is published without the settings that produced it.
- A slow or fast run that computed the wrong answer is rejected.

## Non-Goals

- Ranking against other frameworks. Energy measurement. Multithreaded results.

## Proposed Design

### Protocol `v0.1`

| Benchmark | Settings |
|---|---|
| `prefill` | Prompt lengths 32, 128, 512; 1 warmup, 5 iterations |
| `decode` | 128-token prompt, 64 new greedy tokens; 1 warmup run, 5 iterations; every per-token time is kept |
| `matmul` | 576 by 1536 weights in `f32` and `bf16`, 1 and 32 input rows; 20 warmups, 100 iterations |
| `kernels` | Each other kernel on one row with the sizes of the model below, 128 + 64 cached rows for `attend`; 20 warmups, 100 iterations |
| `memory` | Peak resident memory after load and after decode; KV-cache bytes |
| `load` | Model and tokenizer from files, as `load_ms` in [the metrics](../spec/05-observability.md#metrics); 1 warmup, which fills the file cache, 5 iterations |
| `encode` | 1,000,000 bytes of English text, `LICENSE-APACHE` repeated; 1 warmup, 5 iterations |
| `bundle` | Raw and gzip -9 size of `bloodtorch.wasm` |

Prompts are fixed token-id lists in `fixtures/llm/`, so tokenizer changes do not affect them. Model: SmolLM2-135M-Instruct at the pinned revision. Greedy, `max_seq` 1,024, autograd off, probe off. The decode run's ids are compared with the golden; a mismatch discards the result and exits 1.

GFLOP/s counts one multiplication and one addition per inner-product term: `2 * m * k * n / seconds / 1e9`.

Statistics are median, first and third quartile, minimum, maximum, and for decode the 95th percentile, computed by linear interpolation between order statistics. The first decoded token belongs to prefill latency and is excluded from decode. So is the last, because that call only selects a token.

### Snapshot

Schema `bloodtorch.bench.v1`:

```json
{
  "schema": "bloodtorch.bench.v1",
  "protocol": "v0.1",
  "created": "2026-12-30T00:00:00Z",
  "source": { "commit": "0000000000000000000000000000000000000000", "dirty": false },
  "toolchain": { "blood": "0.0.28", "cpu_target": "default", "flags": ["--release"] },
  "target": "aarch64-apple-darwin",
  "host": { "cpu": "example", "cores": 1, "memory_bytes": 1, "os": "example", "runner": "local", "js_engine": null },
  "model": { "repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "revision": "example", "dtype": "bf16" },
  "results": [
    {
      "name": "decode",
      "params": { "prompt_tokens": 128, "new_tokens": 64 },
      "unit": "ms/token",
      "iterations": 5,
      "warmup": 1,
      "batch": 1,
      "samples": 315,
      "median": 0.0, "q1": 0.0, "q3": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0
    }
  ]
}
```

Values above illustrate types only. Fields are required, and `js_engine` may be `null`, as may `model` in a snapshot without a model benchmark. `batch` is the number of runs that one sample times together. A benchmark that the platform cannot measure has only `name`, `params`, and a `skipped` reason. `p95` appears only for `decode`. For `bundle` and `memory`, `iterations` is 1 and the statistics are equal.

A program cannot see how it was compiled. The protocol therefore fixes the build to `blood run --release` without other flags, and `cpu_target` is the value of `BLOOD_CPU`, or `default`.

### Commands

```text
bloodtorch-bench run [--only <name>] [--out <file>]
bloodtorch-bench compare <base> <head>
```

`compare` refuses snapshots whose protocol, target, CPU, `cpu_target`, or model differ. A change is a regression when the head median is worse than the base median by more than 10 percent and the interquartile ranges do not overlap. Units that end in `/s` are better when larger, all others when smaller. The exit code is 1 for a refusal and 0 otherwise, also after a regression.

### WebAssembly

A Node script runs the same protocol through the ABI of [RFC-0015](RFC-0015-wasm-abi-and-playground.md) and writes the same schema with `js_engine` set. Resident memory is replaced by the size of linear memory. `kernels` is native only.

### Publication

CI on the default branch writes one snapshot per target and commits none. The site build receives them as artifacts and shows the latest with commit, date, CPU, and runner label. Reference-machine snapshots are committed by hand under `bench/snapshots/` at each milestone.

### Gates

| Check | Effect |
|---|---|
| Greedy ids match | Hard gate |
| Bundle size within [budget](../spec/08-performance-budget.md) | Hard gate |
| Timing regression by the `compare` rule | Warning annotation |
| Missing or malformed snapshot | Hard gate |

### Failure modes

| Failure | Response |
|---|---|
| Peak memory unavailable on a platform | Result omitted with a `skipped` reason; never zero |
| Uncommitted changes in the tree | `dirty: true`; publication refuses it |
| Clock resolution too coarse | Iterations are batched until a sample lasts at least 1 ms, and the batch size is recorded |

## Alternatives Considered

- **`blood bench`.** Good for microbenchmarks. Rejected as the harness: upstream refuses benchmark functions that need services, and it has no notion of model runs. Kernel authors may still use it locally.
- **Fail CI on timing.** Rejected: PRD section 6 calls for warnings, and shared runners would make the gate flaky.
- **Store history in the repository automatically.** Rejected: bot commits on each merge add noise. Artifacts and milestone snapshots are enough for v0.1.

## Drawbacks

- Timing regressions can merge if reviewers ignore warnings.
- Numbers from hosted runners describe those runners, not user machines.

## Migration / Rollout

The schema and `matmul` land first, since kernels need them. Model benchmarks follow M4.

## Testing Strategy

- Schema validation of every produced snapshot.
- Quartile and percentile functions against hand-computed cases with 1, 2, 4, and 5 samples.
- `compare`: regression, improvement, overlapping ranges, and each refusal reason.
- A deliberately wrong golden makes `run` exit 1 and write nothing.

## Open Questions

None.

## References

- PRD section 2, FR 9, section 6, milestone M5.
- [Performance budget](../spec/08-performance-budget.md).
