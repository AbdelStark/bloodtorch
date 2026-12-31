# RFC-0009: Checkpoint loading: safetensors, config, and HubIO sources

- Status: Accepted
- Authors: AbdelStark
- Created: 2026-12-30
- Target milestone: v0.1-M3

## Summary

The loader treats every checkpoint file as untrusted. It parses and validates the complete safetensors header, the shard index, and `config.json`, matches them against the model's parameter list, and only then reads tensor data, one tensor at a time, into storage of the checkpoint's own dtype.

## Motivation

PRD FR 5 requires verifying "header bounds, tensor byte offsets, dtypes, and expected parameter shapes before mapping any tensor data", with failures reported through `LoadError`. PRD section 6 requires half-precision storage without eager expansion.

## Goals

- No read outside a file, no allocation larger than the file justifies, and no partially loaded model.
- Peak memory during load: final model size plus one 1 MiB read buffer.
- One loader for local directories, HTTPS, and the browser.

## Non-Goals

- Writing safetensors. Pickle checkpoints. GGUF. Executing repository code. Gated or private repositories.

## Proposed Design

### Types

```blood
namespace bt.hub

@derive(Show, Eq) pub enum LoadError {
    NotFound { file: str }
    Io { file: str, detail: str }
    ShortRead { file: str, at: u64, want: u64 }
    HeaderTooLarge { file: str, len: u64 }
    BadHeader { file: str, at: u64, detail: str }
    BadOffsets { tensor: str, begin: u64, end: u64 }
    UnsupportedDType { tensor: str, dtype: str }
    DuplicateTensor { tensor: str }
    MissingTensor { tensor: str }
    UnexpectedTensor { tensor: str }
    ShapeMismatch { tensor: str, want: Vec<u64>, got: Vec<u64> }
    BadIndex { detail: str }
    UnsafePath { path: str }
    BadConfig { field: str, detail: str }
    UnsupportedConfig { field: str, value: str }
    BadTokenizer { detail: str }
    UnsupportedTokenizer { component: str, value: str }
    DigestMismatch { file: str }
}

pub struct TensorInfo { pub name: str, pub dtype: bt.DType, pub shape: Vec<u64>, pub begin: u64, pub end: u64 }
/// Entries sorted by `begin`. Offsets are relative to the data section.
pub struct Header { pub tensors: Vec<TensorInfo>, pub data_start: u64 }

/// Parses JSON header text. `data_len` is the byte length of the data section.
pub fn parse_header(file: str, json: [u8], data_start: u64, data_len: u64) -> Header fails { LoadError }
/// Lists shard files for a repository: one file, or those named by the index.
pub fn resolve_shards() -> Vec<str> needs { bt.HubIO } fails { LoadError }
pub fn load_into<M: bt.nn.Module>(mut m: M, tied: [str]) -> () needs { bt.HubIO } fails { LoadError }
pub fn sha256(file: str) -> [u8; 32] needs { bt.HubIO } fails { LoadError }
```

### Validation rules

Applied in order. Data is read only after all rules pass for all shards.

- **ST-1.** File length is at least 8. The first 8 bytes are a little-endian `u64` header length `n`, with `n <= 100_000_000` and `8 + n <= file_size`.
- **ST-2.** The header is valid UTF-8 JSON whose root is an object, starting with `{`. Trailing spaces are allowed.
- **ST-3.** `__metadata__`, if present, maps strings to strings. It is otherwise ignored.
- **ST-4.** Every tensor has exactly `dtype`, `shape`, and `data_offsets`. Names are unique within a file and across shards.
- **ST-5.** `dtype` is `F32`, `F16`, or `BF16`.
- **ST-6.** `begin <= end <= data_len`, and `end - begin` equals the checked product of the shape times the element size.
- **ST-7.** Sorted by `begin`, tensors tile the data section exactly: the first begins at 0, each begins where the previous ends, and the last ends at `data_len`.
- **ST-8.** The set of names equals the module's parameters, except for tied names listed in `tied`, which may be absent. Shapes match exactly.
- **ST-9 (sharded).** In `model.safetensors.index.json`, each `weight_map` value is a bare file name: no `/`, no `\`, not `.` or `..`. Every mapped tensor exists in its named shard, and every shard tensor is mapped.

If both `model.safetensors` and the index exist, the single file is used, as in `transformers`.

### Reading

Tensors load in file order. Bytes arrive through `HubIO.read_at` in chunks of at most 1 MiB and are decoded little-endian into a `Vec` reserved to the exact element count. `F16` and `BF16` stay in their format. The assembled tensor moves into the module through `Module.assign`.

### Configuration

```blood
namespace bt.hub

@derive(Copy, Eq, Show) pub enum Arch { Llama, Qwen2 }

pub struct ModelConfig {
    pub arch: Arch
    pub vocab_size: u64
    pub hidden_size: u64
    pub intermediate_size: u64
    pub num_layers: u64
    pub num_heads: u64
    pub num_kv_heads: u64
    pub head_dim: u64
    pub max_positions: u64
    pub rms_norm_eps: f64
    pub rope_theta: f64
    pub tie_word_embeddings: bool
    pub qkv_bias: bool
    pub o_bias: bool
    pub mlp_bias: bool
    pub eos_token_ids: Vec<u32>
}

/// `generation` is the text of generation_config.json, when the file exists.
pub fn parse_config(config: str, generation: Option<str>) -> ModelConfig fails { LoadError }
```

| Source field | Rule |
|---|---|
| `model_type` | `llama` or `qwen2`; otherwise `UnsupportedConfig` |
| `num_key_value_heads` | Defaults to `num_attention_heads`; must divide it |
| `head_dim` | Defaults to `hidden_size / num_attention_heads`, which must be exact; must be even |
| `hidden_act` | Must be `silu` |
| `rope_theta` | Read from the top level or from `rope_parameters.rope_theta`; default 10000 |
| `rope_scaling`, `rope_parameters.rope_type` | Must be null or `default` |
| `use_sliding_window` | Must be false or absent. `sliding_window` is then ignored |
| `attention_bias` | Llama: applies to q, k, v, and o; default false. Qwen2: q, k, v have bias and o does not, regardless of the file |
| `mlp_bias` | Llama only; default false |
| `tie_word_embeddings` | Default false |
| `eos_token_id` | Integer or list, from `generation_config.json` first, then `config.json` |

Unknown fields are ignored. Known fields with unsupported values are errors, because ignoring them would produce plausible but wrong text.

`generation_config.json` may contain sampling defaults. The loader does not apply them; [RFC-0012](RFC-0012-generation-sampling-and-cli.md) explains why.

### Sources

- **Local directory.** `<model>` is a path containing `config.json`.
- **Hugging Face cache.** `<model>` is `org/name` and a snapshot exists under the standard cache directory, honoring `HF_HOME`. Symlinks inside a snapshot are followed; the resolved path must stay within the cache root.
- **HTTPS.** `bt_host.HubHttp` issues range requests to `https://huggingface.co/{repo}/resolve/{revision}/{file}` and follows redirects to HTTPS hosts only. It is used only with `--download`. Files are streamed to a temporary name, checked, and renamed. They are stored in the Hugging Face cache, in the snapshot of the commit that `{revision}` names. A missing file is fetched whole, because the loader reads every tensor; a range request resumes an interrupted one. For the two reference checkpoints, `fixtures/models.json` pins revision and SHA-256, and a mismatch fails with `DigestMismatch`.

The upstream TLS implementation is unaudited. The pinned digests protect the reference checkpoints. Every file without a recorded digest gives a warning naming this limitation.

### Failure modes

Every rule above maps to one `LoadError` variant. On any failure the partially filled module is dropped and never returned. A file that changes size between validation and reading yields `ShortRead`.

## Alternatives Considered

- **Memory-map the file** with `std.sys.Fs.mmap_ro_os`. Loads instantly and shares pages. Rejected for v0.1: tensors would borrow from a linear mapping that must outlive the model, the browser has no equivalent, and truncation by another process would crash. Revisit if load time becomes a problem.
- **Skip unexpected tensors with a warning.** Friendlier. Rejected: an unexpected tensor usually means an unsupported architecture variant.
- **Allow gaps between tensors.** Rejected: the reference safetensors implementation rejects them.
- **The upstream `http` package.** A full client. Rejected: it requires a process and a scheduler capability, which `host` does not hold. One GET with a range and redirects is small.
- **Shell out to `curl`.** Uses an audited TLS stack. Rejected: it adds a process capability and platform dependence. Users who prefer it can download separately and pass a directory.

## Drawbacks

- Loading copies all weights once.
- Strictness rejects some checkpoints that other tools accept.

## Migration / Rollout

Header parsing lands first against committed fixtures, then the configuration parser, then `load_into`, then HTTPS.

## Testing Strategy

- One corrupted fixture per rule ST-1 to ST-9, each asserting the exact variant.
- Fuzz: `parse_header` over mutated valid headers never traps and never returns offsets violating ST-6 or ST-7.
- Header of each reference checkpoint: 272 tensors and 269,030,016 data bytes; 290 tensors and 988,065,536 data bytes.
- Sharded: a synthetic three-shard model loads to the same bits as its single-file form.
- Config: both reference files parse to recorded values; one test per row of the table above.
- Path safety: `weight_map` values `../x`, `/etc/passwd`, and `a\b` yield `UnsafePath`.
- Memory: loading a 64 MB synthetic model peaks below 64 MB plus 8 MB of live heap.

## Open Questions

None.

## References

- PRD FR 1, FR 5, section 6.
- safetensors format specification.
- [Security](../spec/06-security.md), [RFC-0007](RFC-0007-module-protocol.md).
