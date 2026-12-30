# 01 Architecture

## Packages

```text
           cli        bench                     wasm
             \        /   \                      |
              \      /     \                     |
               host         +------> lib <-------+
                 \                    ^
                  +-------------------+
                                      |
                                    regex
```

`lib` (package `bloodtorch`, namespace `bt`) contains all behavior. `host`, `wasm`, `cli`, and `bench` adapt it to an environment. Arrows point to dependencies. `lib` depends only on the first-party `regex` package, and neither has host capabilities. [RFC-0002](../rfcs/RFC-0002-repository-and-package-boundaries.md) defines the layout and its enforcement.

`spec/` (Lean), `tools/` (Python), and `site/` (web) are not Blood packages. `spec/` and `tools/` produce fixtures. `site/` consumes the wasm module and benchmark snapshots.

## Modules of the core

| Module | Responsibility | May use | RFC |
|---|---|---|---|
| `tensor` | Layout, storage, views, KV cache, buffer pool, service declarations | nothing | 0003, 0005, 0008 |
| `ops` | Kernels over slices | nothing | 0004 |
| `autograd` | Tape and backward rules | `tensor`, `ops` | 0006 |
| `nn` | Layers and functional operations | `tensor`, `ops`, `autograd` | 0007 |
| `hub` | Safetensors, configuration, tokenizer, chat formats | `tensor`, `nn` (trait only), `regex` | 0009, 0010 |
| `models` | Llama, generation, sampling | all of the above | 0011, 0012 |

The rule is acyclic except for two declared pairs, in which `tensor` names plain data without logic. `bt.Tensor` holds an `Option<bt.autograd.NodeId>`, and the `Autograd` service names `TapeOp` and `Tape`, all in `autograd/types.blood`. The `HubIO` service fails with `bt.hub.LoadError`, in `hub/error.blood`. A policy check rejects any other upward reference.

## Data flow: load

```text
source (directory, HTTPS, browser)
  -> HubIO.size / read_at
  -> parse_config        -> ModelConfig  -> Llama.new (zero weights, all shapes known)
  -> parse_header(s)     -> Header       -> match names and shapes against named_parameters
  -> read tensors        -> Storage      -> Module.assign
  -> Tokenizer.from_json -> Tokenizer
```

No tensor bytes are read until configuration, headers, and the parameter list agree.

In prose: the loader first builds the model skeleton from the configuration, which fixes every expected shape. It then checks each shard's header against that list. Only after the complete match does it read data, one tensor at a time.

## Data flow: generate

```text
prompt text -> ChatFormat.render -> Tokenizer.encode -> ids
  -> Session.open: prefill, one position at a time, logits for the last
  -> repeat Session.next: select token -> stop check -> Llama.step -> logits
  -> StreamDecoder.push -> text
```

`Session` owns the KV cache, buffer pool, and logits. The model is borrowed for each call and never modified.

## Execution model

- One thread on every target. There is no shared mutable state apart from the mutexes inside stateful layers, which are never contended.
- All host contact is synchronous. In the browser this holds because the module runs in a dedicated worker.
- A program root installs layers once. The CLI root installs `CpuHost`, `NoGrad`, `Rng.Replay` or `RngLive`, a `HubIO` layer, and a `Probe` layer. The wasm exports install `WasmHost`, `NoGrad`, `Rng.Replay`, `HubBrowser`, and a timing probe.

## Ownership

| Object | Kind | Owner | Freed |
|---|---|---|---|
| Weights | `Tensor` | Model | When the model is dropped |
| Activations on the inference path | `Scratch` slices | `BufferPool` | `BufferPool.close` |
| Activations on the `forward` path | `Tensor` | Caller | After last use |
| Keys and values | `KvCache` | `Session` | `Session.close` |
| Tape entries | `Tape` | `Autograd.Record` layer | `backward`, or the end of `provide` |

## Determinism

For a fixed checkpoint, prompt, options, and seed, output token ids are the same on every supported target. This follows from NUM-3 (kernels), GEN-1 to GEN-4 (selection), and the pinned random stream. Timings and logs are not deterministic.

## Extension points

| Extension | Where | Not required |
|---|---|---|
| New checkpoint family | `parse_config`, a model struct | Changes to loader or kernels |
| New model source | A `HubIO` layer | Core changes |
| Accelerated device after v0.1 | New RFC extending `Device` | Changes to model code that calls `nn` |
| New chat format | A `ChatFormat` case and digest | Tokenizer changes |
