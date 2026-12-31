# RFC-0008: Linear KV cache and buffer pool

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M4

## Summary

`KvCache` and `BufferPool` are linear types: the compiler rejects a program that drops one without closing it or uses one after closing. The cache is allocated once for a maximum length, and reads are limited to the committed length. After the first decode step, decoding performs no heap allocation.

## Motivation

PRD section 2 requires linear ownership of KV-cache pages and scratch arenas so that decoding "reuses memory deterministically without leaking or aliasing". PRD FR 4 adds that stale slices must not be read past `seq_len`.

## Goals

- Reading an uncommitted or stale cache position is impossible through the public API.
- Zero allocations per decoded token in the steady state.
- Memory use is known before generation starts.

## Non-Goals

- Paged, quantized, or sliding-window caches; batch size above one; prefix sharing between sessions.

## Proposed Design

### KV cache

```blood
namespace bt

pub struct KvShape { pub layers: u64, pub kv_heads: u64, pub head_dim: u64, pub max_seq: u64 }

pub linear struct KvCache {
    priv keys: Vec<f32>
    priv values: Vec<f32>
    priv shape: KvShape
    priv len: u64
    priv pending: u64
    priv block: u64
}

@derive(Copy, Eq, Show) pub enum CacheError {
    Full { max_seq: u64 }
    TooLarge
}

pub fn KvCache.open(shape: KvShape) -> KvCache fails { CacheError }
/// Writes a block of positions for one layer, from index `len` on. Each position is a row of
/// kv_heads * head_dim values. Every layer of a block writes the same number of positions.
pub fn KvCache.write(mut c: KvCache, layer: u64, k: [f32], v: [f32]) -> () fails { CacheError }
/// Publishes the pending positions. Traps unless every layer wrote them.
pub fn KvCache.commit(mut c: KvCache) -> () requires c.pending == c.shape.layers
/// Discards positions at and beyond `len`.
pub fn KvCache.truncate(mut c: KvCache, len: u64) -> () requires len <= c.len
pub fn KvCache.seq_len(c: KvCache) -> u64
pub fn KvCache.bytes(shape: KvShape) -> Option<u64>
pub fn KvCache.close(move c: KvCache) -> ()
```

Layout is `[layer][head][position][head_dim]`, so the rows that one head's attention scans are contiguous. Accessors `keys(c, layer, head)` and `values(c, layer, head)` return `[f32]` covering `len` positions, and the pending block too once the layer has written it. A query inside a block must not read the rows after its own position: `bt.ops.attend` takes the number of visible rows.

- **KV-1.** `len + block <= max_seq`, where `block` is the number of pending positions.
- **KV-2.** No accessor returns an element at a position that has not been written since the last `truncate`.
- **KV-3.** A slice borrowed from the cache cannot outlive the next `write`, `commit`, `truncate`, or `close`. The ownership checker enforces this, because those operations take the cache by `mut` or `move`.
- **KV-4.** Layers write in order `0..layers`. `write` traps on another order.

Memory is `2 * layers * kv_heads * head_dim * max_seq * 4` bytes. For the reference checkpoints:

| Model | Bytes per position | At 2,048 positions |
|---|---|---|
| SmolLM2-135M-Instruct (30 layers, 3 KV heads, 64) | 46,080 | 94.4 MB |
| Qwen2.5-0.5B-Instruct (24 layers, 2 KV heads, 64) | 24,576 | 50.3 MB |

### Buffer pool

```blood
namespace bt

/// Fixed scratch buffers for one block of positions, sized from the model configuration.
pub linear struct BufferPool { priv slabs: Vec<Vec<f32>>, priv lent: u64, priv sizes: Vec<u64> }

pub linear struct Scratch { priv buf: Vec<f32>, priv slot: u64 }

pub fn BufferPool.open(sizes: [u64]) -> BufferPool
/// Traps if the slot is already lent. Contents are unspecified.
pub fn BufferPool.lend(mut p: BufferPool, slot: u64) -> Scratch
pub fn BufferPool.give_back(mut p: BufferPool, move s: Scratch) -> ()
pub fn BufferPool.close(move p: BufferPool) -> () requires p.lent == 0
pub fn Scratch.with_data<R>(mut s: Scratch, f: (mut [f32]) -> R from { f }) -> R
```

Because `Scratch` is linear, a path that forgets `give_back` does not compile. `lend` moves the buffer out of the pool, so two live `Scratch` values never alias.

Access goes through a closure, `s.with_data { mut d => ... }`, because the language has no mutable return type. The compiler rejects a direct accessor.

### Lifecycle

```text
open cache, open pool
  prefill: for each block of prompt positions: layers write, commit
  decode:  for each new token:       layers write, commit
close pool, close cache   (also on failure, through defer)
```

### Failure modes

| Failure | Response |
|---|---|
| Prompt plus requested tokens exceed `max_seq` | The generator checks before prefill and returns `ContextOverflow` |
| `write` of more positions than are left | `Full`, before any element is written |
| Byte size overflows `u64`, or exceeds the wasm32 address space | `TooLarge` before allocating |
| Allocation failure | Runtime trap. The wasm host discards the instance |
| Error during a layer after some layers wrote | The block is never committed; `truncate(len)` clears `pending` |

## Alternatives Considered

- **Grow the cache on demand.** Lower peak memory for short outputs. Rejected: growth copies the cache, breaks the zero-allocation goal, and in wasm leaves unrecoverable holes in linear memory.
- **Affine instead of linear types.** Affine values free themselves. Rejected: the PRD asks for linear tracking, and explicit close gives one place to record peak use.
- **`std.mem.Arena` for scratch.** Exists upstream. Rejected for per-token buffers: arena slices cannot leave the block that provides the arena, so each step would allocate again.
- **Store the cache in `bf16`.** Halves memory. Rejected for v0.1: it changes logits relative to the reference.

## Drawbacks

- Memory for `max_seq` positions is committed up front.
- `with_data` closures add nesting in the decode loop.

## Migration / Rollout

Types land before the model. `max_seq` defaults to 2,048 in the CLI and playground, capped by the model's `max_position_embeddings`.

## Testing Strategy

- Compile-fail fixtures: dropping an open cache, using a cache after `close`, and holding a key slice across `write`.
- Model-based test: random sequences of `write`, `commit`, and `truncate` against a list-based model, checking KV-1 and KV-2.
- Steady state: after two decode steps, 32 further steps leave `std.perf.heap_allocs()` unchanged.
- `KvCache.bytes` equals the table above for both reference shapes.

## Open Questions

None.

## References

- PRD section 2 ("Linear buffer & KV-cache lifecycle"), FR 4.
- `anomalyco/blood` v0.0.28 `docs/guide/ownership.md`, "Linear types".
