# JSON schemas

Lean, Python, and Blood exchange data through these documents. Each has a `schema` string of the form `bloodtorch.<name>.v<n>`, and the file `<name>.v<n>.json` here defines it in JSON Schema draft 2020-12.

| Schema | Purpose | Files |
|---|---|---|
| [`trace.v1`](trace.v1.json) | Inputs and outputs of operations as exact bit patterns | `fixtures/**/*.json` from generators, and `--trace` output |
| [`tokenizer.v1`](tokenizer.v1.json) | Tokenizer suite texts and expected ids | `fixtures/tokenizer/` |
| [`tokenizer-codepoints.v1`](tokenizer-codepoints.v1.json) | Assigned Unicode scalars and tokenizer id digests | `fixtures/tokenizer/codepoints.json` |
| [`llm.v1`](llm.v1.json) | Checkpoint prompts, greedy ids, logit gaps, and hidden-state sidecar | `fixtures/llm/suite.json` |
| [`llm-protocol.v1`](llm-protocol.v1.json) | Fixed token-id lists and decode goldens for RFC-0016 | `fixtures/llm/protocol.json` |
| [`fixtures.v1`](fixtures.v1.json) | Size, digest, producer, and command of each generated fixture | `fixtures/manifest.json` |
| [`tolerances.v1`](tolerances.v1.json) | The comparison tolerances of [RFC-0014](../rfcs/RFC-0014-golden-traces-and-differential-testing.md#tolerances) | `fixtures/tolerances.json` |
| [`bench.v1`](bench.v1.json) | Benchmark results with the machine and settings that produced them | `bench/snapshots/` |
| [`models.v1`](models.v1.json) | Pinned reference checkpoints with the digest of each file | `fixtures/models.json` |
| [`pending.v1`](pending.v1.json) | Cases that fail until the library [catches up](../rfcs/RFC-0017-ci-gates-isolation-and-site.md#isolation-rules) with their reference | `fixtures/pending.json` |
| [`timings.v1`](timings.v1.json) | Prefill, decode, and per-span timings from the wasm module | `bt_timings` output |
| [`events.v1`](events.v1.json) | One line of the [command line](../guides/cli.md#events) with `--json` | Standard output of `bloodtorch run --json` |

Readers of `timings.v1` and `events.v1` ignore unknown fields, so an optional field can keep the version. Every other schema rejects unknown fields, so any addition is a new version with a new file. Two rules hold beyond what JSON Schema can express: the number of `bits` in a trace tensor equals the product of its `shape`, and `NaN` and `Infinity` are not JSON.

## Checking

```sh
uv run --directory tools python fixtures.py
```

This validates every document under `fixtures/` and compares each generated file with its digest. A file that the manifest does not list is an error. The manifest omits the files that are edited by hand: itself, `tolerances.json`, `models.json`, `pending.json`, and `README.md`. Files under `fixtures/headers/` are safetensors headers, not schema documents; the validator checks that each is a JSON object and that the manifest lists it. Files under `fixtures/corrupt/` are malformed loader inputs and are not schema documents.
