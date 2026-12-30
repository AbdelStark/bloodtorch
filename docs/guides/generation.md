# Generation

`bt.models.Session` turns prompt ids into a stream of token ids. It tokenizes nothing and prints nothing. The CLI and the browser share this pull interface.

`Session.open` checks the prompt and the sampling values, allocates a `KvCache` and a `BufferPool`, and prefills the prompt. The model is borrowed for each call and is never stored. `Session.next` selects one token from the current logits, then runs `Llama.step` unless generation is done. `Session.close` releases the cache and the scratch buffers.

## Options

`GenerateOptions.max_new_tokens` is the number of ids the session may return. `GenerateOptions.sampling` is `Greedy` or `TopP { temperature, top_p }`. Greedy decoding is plain argmax: the largest logit wins, and the lowest id wins a tie. No processor modifies logits first.

Temperature must be finite and positive. `top_p` must lie in (0, 1]. A temperature of zero on the command line selects `Greedy` before a session is opened.

## Stop

Each id in `ModelConfig.eos_token_ids` ends generation and is not returned (`Done(Eos)`). After `max_new_tokens` ids, the next pull is `Done(MaxTokens)`. If the cache cannot take another position after a generated id, the next pull is `Done(ContextFull)`. A prompt that is empty or that already fills `max_seq` fails at `open`.

## Sampling

Each sampled token consumes one `Rng.uniform` draw. Greedy consumes none. Equal seeds, prompts, and settings give equal ids.

## Failure

`EmptyPrompt`, `ContextOverflow`, and `BadSampling` fail before allocation. A token outside the vocabulary, a position past `max_position_embeddings`, a cache that does not match the model, or a non-finite logit fails during prefill or decode. The session remains closable after a decode failure.
