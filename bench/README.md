# Benchmarks

`bloodtorch-bench` runs the protocol of [RFC-0016](../docs/rfcs/RFC-0016-benchmark-harness.md) and writes a [`bench.v1`](../docs/schemas/bench.v1.json) snapshot. It has two benchmarks so far, `matmul` and `kernels`. `parity/` holds `bloodtorch-parity`, which compares the library with the traces under `fixtures/` ([how to read its report](../docs/development.md#parity-reports)).

## Record

From the repository root, on an idle machine and with a committed tree:

```sh
blood run --release bt.bench.main -- run --out runs/base.json
```

`--only matmul` or `--only kernels` runs one of them. Without `--out` the snapshot goes to standard output. Always pass `--release` and no other build flag: the program cannot see how it was compiled, and the snapshot states what the protocol prescribes. `BLOOD_CPU` is recorded as `cpu_target`.

`matmul` measures `bt.ops.linear`. The run stops without a snapshot if the result differs from the reference kernel in any bit. `kernels` times the other kernels of `bt.ops`, in ms for one row.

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
| `kernels-scalar.json` | the other reference kernels |
| `kernels-vectorized.json` | the other kernels of `bt.ops`, and `matmul` again |

Other programs kept every core busy during all of them. The `matmul` samples for 32 input rows last longest and suffered most, above all with the scalar kernel, so the results for 1 row show the gain best.
