# 08 Performance budget

Targets describe one thread. "Reference machine" is an Apple M4 Max with macOS 26; it is where the probes ran and where milestone snapshots are taken. Hosted runners report numbers but do not gate on them.

## Measured basis

From [feasibility probes](11-feasibility-evidence.md) on the reference machine:

| Quantity | Value |
|---|---|
| Lane-structured dot product, 1,536 elements, native | 25 to 34 GFLOP/s |
| Same, WebAssembly in Node 24 | 6.5 to 7.3 GFLOP/s |
| Plain scalar loop, native | 2.0 to 2.4 GFLOP/s |
| `bf16` to `f32` widening, native | 16 billion elements/s |

One decode step of SmolLM2-135M-Instruct multiplies each of its 134.5 million parameters once, about 269 million floating-point operations. At the measured rates, that is roughly 8 to 11 ms of arithmetic plus 8 ms of widening. A scalar implementation would need more than 110 ms. These figures ignore memory latency, so budgets leave a factor of about two.

## Budgets

| Id | Metric | Native reference | Measured | Browser on same machine | Measured | Gate |
|---|---|---|---|---|---|---|
| PB-1 | `linear`, `f32` weights 576 by 1536 | >= 20 GFLOP/s | 26.3 GFLOP/s | >= 5 GFLOP/s | 26.5 GFLOP/s | warning |
| PB-2 | `linear`, `bf16` weights 576 by 1536 | >= 10 GFLOP/s | 15.1 GFLOP/s | >= 2.5 GFLOP/s | 12.8 GFLOP/s | warning |
| PB-3 | Decode, median, 128-token prompt | <= 40 ms/token | 19.0 ms/token | <= 150 ms/token | 24.3 ms/token | warning |
| PB-4 | Decode, 95th percentile | <= 1.5 times median | 1.01 times | <= 2 times median | 1.01 times | warning |
| PB-5 | Prefill, 128 tokens | >= 30 tokens/s | 110 tokens/s | >= 8 tokens/s | 115 tokens/s | warning |
| PB-6 | Load from a warm file cache | <= 1.5 s | 0.23 s | <= 6 s | 0.30 s | warning |
| PB-7 | Peak memory | Weights + KV cache + 64 MiB | 336.8 MB of 383.4 MB | Weights + KV cache + 96 MiB linear memory | 345.5 MB of 416.9 MB | hard from M5 |
| PB-8 | Heap allocations per decoded token after warmup | 0 | 0 | 0 | 0 | hard |
| PB-9 | `bloodtorch.wasm`, gzip -9 | | | <= 1.5 MiB | 0.45 MiB | hard |
| PB-10 | Encoding, 1 MB of English text | <= 1 s | 0.33 s | <= 4 s | 0.44 s | warning |

The measured values are medians from `bench/snapshots/budget-native.json` and `budget-wasm.json`, recorded on 2026-12-31 on the reference machine with SmolLM2-135M-Instruct. PB-1 and PB-2 are the results for 1 input row. WebAssembly ran in Node 24.22, not in a browser. PB-7 is the larger peak of load and decode, and its limit. `bloodtorch-bench run --only load` measures PB-6 and `--only encode` PB-10, for both targets as [bench/README.md](../../bench/README.md#record) describes. PB-8 is checked by the test LM-3, and in WebAssembly by linear memory that does not grow.

The release build of `bloodtorch.wasm` is 1,267,076 bytes raw and 472,362 bytes after gzip -9, under the 1.5 MiB PB-9 budget. Section sizes of that build: type 2,191; import 70; function 1,322; table 5; memory 3; global 9; export 363; element 64; code 1,128,855; data 134,159. `node bench/wasm/run.mjs --only bundle` reprints the breakdown. If a later build exceeds the budget, dead tables are removed before the budget is reconsidered.

For context, the tolerance of the browser user is the binding constraint: 150 ms per token is about seven tokens per second.

## Memory accounting

| Item | SmolLM2, `max_seq` 1,024 | Qwen2.5-0.5B, `max_seq` 2,048 |
|---|---|---|
| Weights, `bf16` | 269.0 MB | 988.1 MB |
| KV cache, `f32` | 47.2 MB | 50.3 MB |
| Logits | 0.2 MB | 0.6 MB |

## Optimization order

1. Lane-structured kernels (NUM-1) replace scalar reference loops.
2. Row tiling in `linear`, so one input row is multiplied by several weight rows per pass.
3. Fused loops for the SwiGLU block and normalization, as PRD section 6 suggests, provided bits do not change. Not done, see below.
4. Blocked prefill, so weights are read once for several positions.

Each step is a separate change with before and after snapshots. Steps that do not improve the decode or prefill median by at least 5 percent on the reference machine are not merged, because they add code without a measurable benefit.

Step 3 cannot reach 5 percent. On the reference machine with SmolLM2-135M-Instruct, `bench/snapshots/kernels-vectorized.json` gives 0.0059 ms for `silu` of one row and 0.00013 ms for `rms_norm` of one row. A token needs 30 of the first and 61 of the second, 0.19 ms together, and a decode step takes at least 13.9 ms. Removing both would save 1.4 percent, and fusion removes less, because the calls of `exp` remain. In a sampled profile of 128 decoded tokens, `linear` has 91 percent of the samples and `exp` 1.2 percent.

## Profiling procedure

1. `blood profile <entry> --lines` finds where time goes.
2. `blood profile <entry> --fn <name> --asm` shows whether a loop vectorized and which bounds checks remain.
3. `blood profile <entry> --alloc` lists allocations in the decode loop.
4. `bloodtorch-bench compare` confirms the change on snapshots taken in one sitting.

Results are compared only when `compare` accepts them.

## Failure modes

| Failure | Response |
|---|---|
| A timing budget is missed on the reference machine at a milestone | Milestone notes state the number; an issue is filed; release is not blocked |
| A hard budget is missed | Gate fails |
| Bit equality prevents reaching a budget | Amend NUM-1 for all targets through RFC-0004; never add an exception for one |
