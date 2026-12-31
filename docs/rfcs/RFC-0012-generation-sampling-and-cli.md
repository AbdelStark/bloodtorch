# RFC-0012: Generation loop, sampling, and command line

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M4

## Summary

`bt.models.generate` tokenizes nothing and prints nothing: it turns prompt ids into a stream of token ids through a pull interface that the CLI and the browser share. Greedy decoding is defined as plain argmax with no logit processors, and the reference is generated the same way. `bloodtorch run` is the only command in v0.1.

## Motivation

PRD FR 2 requires streamed text "matching Hugging Face `transformers` greedy token IDs". That phrase needs a definition. `transformers.generate` reads defaults from `generation_config.json`, and Qwen2.5-0.5B-Instruct sets `repetition_penalty: 1.1` there. The penalty modifies logits even when sampling is off, so an unqualified "greedy" reference would not be argmax.

## Goals

- Greedy output equal to the reference ids for every prompt in the suite.
- Identical sampled output for equal seed, prompt, and settings on every target.
- Standard output that carries only generated text, so it can be piped.

## Non-Goals

- Beam search, top-k, repetition penalty, stop strings, batch generation, an interactive chat loop, and an HTTP server.

## Proposed Design

### Interface

```blood
namespace bt.models

@derive(Copy, Eq, Show) pub enum Sampling {
    Greedy
    TopP { temperature: f32, top_p: f32 }
}

@derive(Copy, Eq, Show) pub enum StopReason { Eos, MaxTokens, ContextFull }

pub struct GenerateOptions { pub max_new_tokens: u64, pub sampling: Sampling }

@derive(Copy, Eq, Show) pub enum Next { Token(u32), Done(StopReason) }

@derive(Show, Eq) pub enum GenerateError {
    EmptyPrompt
    ContextOverflow { prompt: u64, max_seq: u64 }
    BadSampling { field: str }
}

/// Owns the cache and scratch buffers for one conversation turn.
pub linear struct Session { priv cache: bt.KvCache, priv pool: bt.BufferPool, priv logits: Vec<f32>, priv produced: u64, priv options: GenerateOptions, priv done: Option<StopReason> }

pub fn Session.open(m: bt.models.llama.Llama, prompt: [u32], move options: GenerateOptions, max_seq: u64) -> Session needs { bt.Device, bt.Probe } fails { GenerateError, bt.models.llama.ModelError, bt.CacheError }
/// Selects a token from the current logits, then runs the model on it unless generation is done.
pub fn Session.next(mut s: Session, m: bt.models.llama.Llama) -> Next needs { bt.Device, bt.Rng, bt.Probe } fails { bt.models.llama.ModelError, bt.CacheError }
pub fn Session.close(move s: Session) -> ()

pub fn argmax(logits: [f32]) -> u32 requires logits.len() > 0
pub fn sample_top_p(logits: [f32], temperature: f32, top_p: f32) -> u32 needs { bt.Rng }
```

### Selection rules

- **GEN-1 (greedy).** The token with the largest logit; the lowest id wins a tie. No processor modifies logits first.
- **GEN-2 (stop).** An end-of-sequence id from `ModelConfig.eos_token_ids` ends generation and is not emitted.
- **GEN-3 (top-p).** Divide logits by temperature and apply softmax. Sort by probability descending, then id ascending. Keep the shortest prefix whose cumulative probability reaches `top_p`, always at least one token. Renormalize, draw one uniform value `u`, and return the first token whose cumulative probability exceeds `u`.
- **GEN-4 (draws).** Each sampled token consumes exactly one `Rng.uniform` call. Greedy consumes none.

`temperature` must be finite and positive, and `top_p` must lie in (0, 1]. A temperature of zero on the command line selects `Greedy`.

### Definition of greedy parity

The reference uses `model.generate` in `float32` with eager attention and an explicit generation configuration: `do_sample=False`, `repetition_penalty=1.0`, `max_new_tokens=64`. `bloodtorch` ignores sampling fields in `generation_config.json`. When that file requests a processor that BloodTorch lacks, the CLI writes one warning naming the field.

### Command line

```text
bloodtorch run <model> --prompt <text>
    <model>               directory, or org/name present in the local cache
    --prompt <text>       "-" reads standard input
    --system <text>       system message; default comes from the chat format
    --raw                 encode the prompt without a chat template
    --max-new-tokens <n>  default 256
    --max-seq <n>         default 2048, capped by the model
    --temperature <x>     default 0 (greedy)
    --top-p <x>           default 1.0; requires --temperature above 0
    --seed <n>            default: drawn from the system and reported
    --download            allow fetching missing files over HTTPS
    --revision <rev>      default the cached commit, else main; requires --download
    --stats               timing summary on standard error
    --trace <file>        write probe tensors in the golden format
    --json                one JSON object per event on standard output
```

| Exit code | Meaning |
|---|---|
| 0 | Generation finished, for any stop reason |
| 1 | Input or output failure, including a missing model |
| 2 | Usage error |
| 3 | Model rejected: `LoadError` other than I/O |
| 4 | Generation failed: `GenerateError`, `ModelError`, `CacheError`, `TokenizeError` |
| 101 | Runtime trap; a defect |

JSON events, one per line, schema `bloodtorch.events.v1`: `start` (model, prompt token count, seed, options), `token` (id, text), `done` (reason, token counts, timings), `error` (code, message).

A closed output pipe ends the process quietly with code 0. The session is closed by `defer` on every path.

### Failure modes

| Failure | Response |
|---|---|
| Prompt encodes to no tokens | `EmptyPrompt` |
| Prompt alone fills `max_seq` | `ContextOverflow` before any computation |
| Cache fills while decoding | `Done(ContextFull)`, not an error |
| `--top-p` with temperature 0 | Usage error |

## Alternatives Considered

- **Implement repetition penalty and honor `generation_config.json`.** Matches `transformers` defaults. Rejected: PRD section 2 scopes sampling to temperature and top-p, and hidden defaults from a data file make output harder to explain.
- **Compare sampled ids with PyTorch.** Rejected: `torch.multinomial` consumes its generator differently. Parity covers the filtered distribution instead.
- **A callback per token.** Simple for the CLI. Rejected: the browser must return control between tokens, and closures cannot name failures.
- **`--download` on by default.** Convenient. Rejected: a run command should not fetch hundreds of megabytes over an unaudited TLS stack without being asked.

## Drawbacks

- A Qwen2.5 user comparing with default `transformers` output will see differences. The warning and documentation explain them.
- Top-p sorts the vocabulary for each token: 151,936 entries for Qwen2.5.

## Migration / Rollout

Greedy with `--raw` first, then chat formats, sampling, JSON events, and `--download`.

## Testing Strategy

- Greedy parity: eight prompts for each reference checkpoint, 64 new tokens, exact ids.
- GEN-3: kept set and renormalized probabilities against PyTorch on random logits, at 1e-6.
- Boundary cases: `top_p` 1.0 keeps everything; a tiny `top_p` keeps one token; equal logits resolve by id.
- Seed replay: two runs with the same seed emit equal ids; native and wasm runs emit equal ids.
- Statistical: 100,000 draws from a five-token distribution match expected frequencies by chi-squared test at p > 0.001 with a fixed seed.
- CLI: one test per exit code, standard output contains only text, and a closed pipe exits 0.

## Open Questions

None.

## References

- PRD section 2, FR 2, milestone M4.
- Holtzman et al., "The Curious Case of Neural Text Degeneration", 2020.
- [Error model](../spec/04-error-model.md).
