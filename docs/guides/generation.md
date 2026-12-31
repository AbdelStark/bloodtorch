# Generation

`bt.models.Session` turns prompt ids into a stream of token ids. It tokenizes nothing and prints nothing. The CLI and the browser share this pull interface.

`Session.open` checks the prompt and the sampling values, allocates a `KvCache` and a `BufferPool`, and prefills the prompt. The model is borrowed for each call and is never stored. `Session.next` selects one token from the current logits, then runs `Llama.step` unless generation is done. `Session.close` releases the cache and the scratch buffers.

This program generates three tokens from a small model whose weights are all zero. Every logit is equal, so greedy decoding picks the lowest id:

```blood
namespace demo

priv const CONFIG: str = r#"{"model_type":"llama","vocab_size":32,"hidden_size":8,"intermediate_size":16,
    "num_hidden_layers":1,"num_attention_heads":2,"max_position_embeddings":16,"rms_norm_eps":1e-5,
    "hidden_act":"silu","eos_token_id":2}"#

pub fn main() -> u8 {
    try {
        // Every weight is zero. `Llama.load` reads a real checkpoint through `bt.HubIO`.
        let model = bt.models.llama.Llama.new(bt.hub.parse_config(CONFIG, .None)?)?
        let options = bt.models.GenerateOptions { max_new_tokens: 3, sampling: .Greedy }
        provide { std.sys.Host, bt.Device.CpuHost, bt.Probe.Off, bt.Rng.Replay(0) } {
            let session = bt.models.Session.open(model, [5, 6, 7], options, 16)?
            defer session.close()
            loop {
                match session.next(model)? {
                    .Token(id) => std.sys.Stdio.write_out("$id\n")?
                    .Done(reason) => { std.sys.Stdio.write_out("${reason}\n")?; break }
                }
            }
        }
        0
    } catch { _ => 1 }
}
```

```text
0
0
0
StopReason.MaxTokens
```

## Options

`GenerateOptions.max_new_tokens` is the number of ids the session may return. `GenerateOptions.sampling` is `Greedy` or `TopP { temperature, top_p }`. Greedy decoding is plain argmax: the largest logit wins, and the lowest id wins a tie. No processor modifies logits first.

Temperature must be finite and positive. `top_p` must lie in (0, 1]. A temperature of zero on the command line selects `Greedy` before a session is opened.

## Stop

Each id in `ModelConfig.eos_token_ids` ends generation and is not returned (`Done(Eos)`). After `max_new_tokens` ids, the next pull is `Done(MaxTokens)`. If the cache cannot take another position after a generated id, the next pull is `Done(ContextFull)`. A prompt that is empty or that already fills `max_seq` fails at `open`.

## Sampling

Each sampled token consumes one `Rng.uniform` draw. Greedy consumes none. Equal seeds, prompts, and settings give equal ids.

## Failure

`EmptyPrompt`, `ContextOverflow`, and `BadSampling` fail before allocation. A token outside the vocabulary, a position past `max_position_embeddings`, a cache that does not match the model, or a non-finite logit fails during prefill or decode. The session remains closable after a decode failure.
