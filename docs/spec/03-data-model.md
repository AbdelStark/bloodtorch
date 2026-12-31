# 03 Data model

## Core types

| Type | Role | Definition |
|---|---|---|
| `DType`, `Storage`, `Layout`, `Tensor`, `TensorView` | Numeric data | [RFC-0003](../rfcs/RFC-0003-tensor-dtype-and-views.md#types) |
| `TapeOp`, `Tape`, `Grads` | Differentiation | [RFC-0006](../rfcs/RFC-0006-autograd-tape.md#types) |
| `ParamSpec` | Parameter name and shape | [RFC-0007](../rfcs/RFC-0007-module-protocol.md#trait) |
| `KvShape`, `KvCache`, `BufferPool`, `Scratch` | Decode state | [RFC-0008](../rfcs/RFC-0008-kv-cache-and-buffer-pool.md) |
| `TensorInfo`, `Header`, `ModelConfig` | Checkpoint description | [RFC-0009](../rfcs/RFC-0009-checkpoint-loading.md#types) |
| `Tokenizer`, `BpeModel`, `Message` | Text | [RFC-0010](../rfcs/RFC-0010-tokenizer-and-chat-templates.md#interface) |

## Invariant index

Invariants keep these identifiers in code comments and test names, so a search finds every place that relies on one.

| Id | Statement, abbreviated | RFC |
|---|---|---|
| TEN-1 | No layout reaches past its buffer | 0003 |
| TEN-2 | Layouts have closed construction | 0003 |
| TEN-3 | Element counts are overflow-checked | 0003 |
| TEN-4 | Views are read-only | 0003 |
| NUM-1 | Sixteen-lane reduction tree | 0004 |
| NUM-2 | No fused multiply-add | 0004 |
| NUM-3 | Equal bits on every target | 0004 |
| NUM-4 | Tiling never splits a reduction | 0004 |
| NUM-5 | Accumulate in `f32` | 0004 |
| NUM-6 | No host math library | 0004 |
| AG-1 to AG-4 | Tape order, consumption, broadcast, accumulation | 0006 |
| MOD-1 to MOD-3 | Parameter enumeration and assignment | 0007 |
| KV-1 to KV-4 | Capacity, no stale reads, borrow scope, layer order | 0008 |
| ST-1 to ST-9 | Safetensors validation | 0009 |
| LM-1 to LM-3 | Cache equivalence, causality, no allocation | 0011 |
| GEN-1 to GEN-4 | Token selection | 0012 |
| TR-1 to TR-3 | Trace encoding | 0014 |
| ISO-1 to ISO-3 | Change isolation | 0017 |

## Units and representation

- Shapes, strides, offsets, and counts are `u64`. Strides count elements. File offsets count bytes.
- Token ids are `u32`.
- Multi-byte values in files are little-endian, as safetensors requires.
- Text is UTF-8.
- On `wasm32`, a `u64` size that does not fit the address space is rejected before allocation.

## Versioned schemas

| Schema | Producer | Consumer | RFC |
|---|---|---|---|
| `bloodtorch.trace.v1` | Lean, Python, `--trace` | Parity tool | [0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md) |
| `bloodtorch.fixtures.v1` | Generators | Parity tool, CI | 0014 |
| `bloodtorch.tolerances.v1` | By hand | Parity tool | 0014 |
| `bloodtorch.pending.v1` | By hand | Parity tool, isolation gate | [0017](../rfcs/RFC-0017-ci-gates-isolation-and-site.md#isolation-rules) |
| `bloodtorch.models.v1` | By hand | Host, site, CI | 0014, 0009 |
| `bloodtorch.tokenizer.v1` | Generators | Parity tool, CI | 0010, 0014 |
| `bloodtorch.llm.v1` | Generators | Parity tool, CI | 0012, 0014 |
| `bloodtorch.bench.v1` | Benchmark harness | `compare`, site | [0016](../rfcs/RFC-0016-benchmark-harness.md) |
| `bloodtorch.events.v1` | CLI `--json` | Scripts | [0012](../rfcs/RFC-0012-generation-sampling-and-cli.md) |
| `bloodtorch.timings.v1` | Wasm module | Playground | [0015](../rfcs/RFC-0015-wasm-abi-and-playground.md) |
| Wasm ABI version 1 | Wasm module | Worker | 0015 |

Rules:

- Every document has a `schema` string. Readers reject a schema they do not know.
- Adding an optional field keeps the version for `events` and `timings`, whose readers ignore unknown fields. All other schemas reject unknown fields, so any addition is a new version.
- A JSON Schema file for each lives in `docs/schemas/`, and CI validates every committed and produced document against it.

### `bloodtorch.models.v1`

```json
{
  "schema": "bloodtorch.models.v1",
  "models": [
    {
      "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
      "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
      "license": "apache-2.0",
      "files": [
        {
          "path": "model.safetensors",
          "bytes": 269060552,
          "sha256": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
        }
      ]
    }
  ]
}
```

The real file lists all four files each model needs.

### `bloodtorch.timings.v1`

```json
{
  "schema": "bloodtorch.timings.v1",
  "prefill": { "tokens": 32, "ms": 0.0 },
  "decode": { "tokens": 16, "ms": 0.0 },
  "layers": [ { "name": "layers.0.self_attn", "calls": 48, "ms": 0.0 } ]
}
```

### `bloodtorch.events.v1`

```json
{"schema": "bloodtorch.events.v1", "event": "start", "model": "path", "prompt_tokens": 12, "seed": 7, "sampling": {"kind": "greedy"}, "max_new_tokens": 256, "max_seq": 2048}
{"schema": "bloodtorch.events.v1", "event": "token", "id": 42, "text": "Hi"}
{"schema": "bloodtorch.events.v1", "event": "done", "reason": "eos", "new_tokens": 1, "prefill_tokens": 12, "prefill_ms": 0.0}
{"schema": "bloodtorch.events.v1", "event": "error", "code": "load.missing_tensor", "message": "text"}
```

## Persistent state

Only the host and browser store data: downloaded model files. Files are written to a temporary name and renamed after verification, so a file under its final name is complete. The library keeps no other state on disk.
