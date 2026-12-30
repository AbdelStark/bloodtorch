# Benchmarks

`bloodtorch-bench` runs the protocol of [RFC-0016](../docs/rfcs/RFC-0016-benchmark-harness.md) and writes a [`bench.v1`](../docs/schemas/bench.v1.json) snapshot. It has one benchmark so far, `matmul`. The other files in this directory compare kernels with the traces under `fixtures/`.

## Record

From the repository root, on an idle machine and with a committed tree:

```sh
blood run --release bt.bench.main -- run --only matmul --out runs/base.json
```

Without `--out` the snapshot goes to standard output. Always pass `--release` and no other build flag: the program cannot see how it was compiled, and the snapshot states what the protocol prescribes. `BLOOD_CPU` is recorded as `cpu_target`.

`matmul` measures `bt.ops.linear`. The run stops without a snapshot if the result differs from the reference kernel in any bit.

## Compare

```sh
blood run --release bt.bench.main -- compare runs/base.json runs/head.json
```

Each result is reported as `regression`, `improvement`, or `unchanged`. A change counts when the medians differ by more than 10 percent and the interquartile ranges do not overlap. Rates such as GFLOP/s are better when larger, and durations and sizes when smaller.

The command refuses, with exit code 1, snapshots whose protocol, target, CPU, `cpu_target`, or model differ, or that share no result. A regression does not change the exit code, because timing never fails a gate.

Snapshots of the reference machine are committed under `bench/snapshots/` and must come from a clean tree:

| Snapshot | Shows |
|---|---|
| `matmul-scalar.json` | the reference kernel, before vectorization |
| `matmul-vectorized.json` | `bt.ops.linear` with 16 vector accumulators |

Other programs kept every core busy during both. The samples for 32 input rows last longest and suffered most, above all with the scalar kernel, so the results for 1 row show the gain best.
