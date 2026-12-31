# RFC-0011: Llama and Qwen2 decoder architecture

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M4

## Summary

One `Llama` struct covers both supported families. They differ only in bias placement, which is configuration. The model offers a single-position `step` that allocates nothing, a `prefill` that calls it and skips logits for all but the last position, and a sequence-level `forward` for parity tests.

## Motivation

PRD section 2 requires a decoder-only Transformer with grouped-query attention, RoPE, SwiGLU, RMSNorm, and optional tied embeddings, verified against a small open checkpoint.

## Goals

- Parameter names equal checkpoint keys.
- Cached decoding equals full-sequence evaluation in bits.
- Per-layer hidden states are observable for parity and timing.

## Non-Goals

- Batch size above one, attention masks from padding, mixture-of-experts, RoPE scaling, sliding-window attention, and training this model.

## Proposed Design

### Structure

```blood
namespace bt.models.llama

pub struct Attention { pub q_proj: bt.nn.Linear, pub k_proj: bt.nn.Linear, pub v_proj: bt.nn.Linear, pub o_proj: bt.nn.Linear }
pub struct Mlp { pub gate_proj: bt.nn.Linear, pub up_proj: bt.nn.Linear, pub down_proj: bt.nn.Linear }
pub struct DecoderLayer { pub self_attn: Attention, pub mlp: Mlp, pub input_layernorm: bt.nn.RMSNorm, pub post_attention_layernorm: bt.nn.RMSNorm }
pub struct Model { pub embed_tokens: bt.nn.Embedding, pub layers: Vec<DecoderLayer>, pub norm: bt.nn.RMSNorm }

/// `Tied` reuses `model.embed_tokens.weight` as the output projection.
pub enum LmHead { Tied, Own(bt.nn.Linear) }

pub struct Llama { pub config: bt.hub.ModelConfig, pub model: Model, pub lm_head: LmHead, priv rope: bt.nn.RotaryEmbedding }

@derive(Show, Eq) pub enum ModelError {
    TokenOutOfRange { id: u32, vocab: u64 }
    PositionOutOfRange { position: u64, max: u64 }
    CacheMismatch
    NonFiniteLogits { position: u64 }
}

pub fn Llama.new(move config: bt.hub.ModelConfig) -> Llama fails { bt.TensorError }
pub fn Llama.load() -> Llama needs { bt.HubIO } fails { bt.hub.LoadError, bt.TensorError }
pub fn Llama.kv_shape(m: Llama, max_seq: u64) -> bt.KvShape
pub fn Llama.scratch_sizes(m: Llama) -> Vec<u64>

/// Runs one token at position `cache.seq_len()`. Writes vocab_size logits when `logits` is present.
pub fn Llama.step(m: Llama, id: u32, mut cache: bt.KvCache, mut pool: bt.BufferPool, mut logits: Option<Vec<f32>>) -> () needs { bt.Device, bt.Probe } fails { ModelError, bt.CacheError }
pub fn Llama.prefill(m: Llama, ids: [u32], mut cache: bt.KvCache, mut pool: bt.BufferPool, mut logits: Vec<f32>) -> () needs { bt.Device, bt.Probe } fails { ModelError, bt.CacheError }

/// Full sequence without a cache. Returns [ids.len(), vocab_size]. Used by parity tests.
pub fn Llama.forward(m: Llama, ids: [u32]) -> bt.Tensor needs { bt.Device, bt.Autograd, bt.Probe } fails { ModelError, bt.TensorError }
```

### Computation for a block of positions

`step` runs a block of one position. `prefill` runs blocks of 32, so that each weight row is read and widened once for all of them. Every line below applies to each position of the block, and attention at position `t` reads the cached rows `0..=t`. By LM-1 the size of a block does not change a bit. When tensor probes are on, `prefill` uses blocks of one position, so that each tensor belongs to one position.

```text
h = embed_tokens[id]
for each layer i:
    a = input_layernorm(h)
    q, k, v = q_proj(a), k_proj(a), v_proj(a)
    rotate q and k by position
    cache.write(i, k, v)
    for each query head r: attend(q[r], keys(i, r / g), values(i, r / g)),  g = num_heads / num_kv_heads
    h = h + o_proj(concatenated heads)
    b = post_attention_layernorm(h)
    h = h + down_proj(silu(gate_proj(b)) * up_proj(b))
cache.commit()
logits = lm_head(norm(h))          only when requested
```

Key and value heads are never physically repeated. Query head `r` reads KV head `r / g`, which equals `repeat_kv` in the reference implementation.

### Rotary embedding

- `inv_freq[j] = 1 / theta^(2j / head_dim)`, computed as the reference does: the exponent and power in `f32`.
- The angle is `f32(position) * inv_freq[j]`, rounded once.
- `cos` and `sin` vectors are the half-length vector repeated twice, and rotation is split-half, matching Hugging Face weights. The interleaved form used by some original Llama code is wrong for these checkpoints. `rope_interleaved: true` in a config is `UnsupportedConfig`.

RISK: `f32` power functions may differ from PyTorch in the last bit, and the error in the angle grows with position. Resolution: compare `inv_freq` with PyTorch for both reference configurations in v0.1-M2. If any entry differs by more than one unit in the last place, compute it in `f64` and round, then re-measure hidden-state error at position 2,000.

### Invariants

- **LM-1.** `forward(ids)` row `t` equals, in bits, the logits from feeding `ids[0..=t]` through `step`. NUM-1 makes this achievable: attention sums over the same `t + 1` terms in the same order on both paths.
- **LM-2.** Changing any token after position `t` does not change row `t`.
- **LM-3.** `step` allocates nothing once the cache, pool, and logits buffer exist.

### Probe points

`embed`, `layers.{i}.input_layernorm`, `layers.{i}.self_attn`, `layers.{i}.mlp`, `layers.{i}`, `norm`, and `logits`. Each emits a tensor when `Probe.enabled()`, and a `begin`/`end` pair around its work for timing. The pair of `layers.{i}` contains the pairs of its parts.

### Failure modes

| Failure | Response |
|---|---|
| Token id at or above `vocab_size` | `TokenOutOfRange` |
| Position at or above `max_positions` | `PositionOutOfRange` |
| Cache shape differs from the model | `CacheMismatch` before any write |
| NaN or infinite logit | `NonFiniteLogits`; generation stops |

## Alternatives Considered

- **Separate `Llama` and `Qwen2` structs.** Mirrors `transformers`. Rejected: the code would be identical except for three booleans.
- **Prefill one position at a time.** The first version. Rejected after measurement: it reads all weights for each prompt token. `bench/snapshots/` holds both.
- **Clone the embedding into `lm_head` when tied.** Uniform code. Rejected: costs 56.6 MB on the smaller checkpoint and 272 MB on the larger.

## Drawbacks

- Position-at-a-time prefill rereads all weights for each prompt token and is limited by memory bandwidth.
- Supporting a third family means auditing one shared struct.

## Migration / Rollout

`forward` lands first and passes hidden-state parity. `step` follows and must satisfy LM-1. Blocked prefill comes last.

## Testing Strategy

- Tiny random model (2 layers, hidden 16, 4 heads, 2 KV heads, vocabulary 32): `forward` against PyTorch at 1e-5 for every probe point, for both bias configurations and both tying settings.
- LM-1 and LM-2 as properties on the tiny model for sequences up to 32.
- Reference checkpoints: per-layer hidden states and logits within the budgets of [RFC-0014](RFC-0014-golden-traces-and-differential-testing.md).
- LM-3 by allocation counters.
- `named_parameters` against the committed checkpoint headers.

## Open Questions

None.

## References

- PRD section 2, milestone M4.
- `transformers` `modeling_llama.py` and `modeling_qwen2.py`.
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021.
- Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints", 2023.
