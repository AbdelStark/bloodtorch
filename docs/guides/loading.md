# Loading

`bt.hub.load_into` fills a module from a checkpoint directory. The source is a `bt.HubIO` layer. Every file is untrusted: headers, the shard index, and tensor bytes are checked before a tensor is stored.

## From memory

A test or a browser can hold the files in memory. This program writes a checkpoint with one tensor and loads it into a layer:

```blood
namespace demo

// A safetensors file: the length of the header in 8 bytes, the header, then the values.
priv fn checkpoint() -> Vec<u8> {
    let header = r#"{"weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]}}"#
    let file: Vec<u8> = []
    push_le(mut file, header.len(), 8)
    for b in std.bytes.of_str(header) { file.push(b) }
    for value in [2.0f32, 3.0] { push_le(mut file, value.to_bits().to_u64(), 4) }
    file
}

// The lowest byte comes first.
priv fn push_le(mut out: Vec<u8>, value: u64, bytes: u64) {
    for i in 0..bytes { out.push(((value >> (8 * i)) & 0xff).to_u8()) }
}

pub fn main() -> u8 {
    let files: Map<str, Vec<u8>> = Map.new()
    files.insert("model.safetensors", checkpoint())
    try {
        let layer = bt.nn.Linear.new(2, 1, false)?
        provide { bt.HubIO.Mem(move files) } { bt.hub.load_into(mut layer, [])? }
        provide { std.sys.Host, bt.Device.CpuHost, bt.Autograd.NoGrad } {
            let y = layer.forward(bt.tensor([10.0, 1.0], [1, 2])?)?
            std.sys.Stdio.write_out("${bt.to_vec(y)}\n")?
        }
        0
    } catch { _ => 1 }
}
```

```text
[23.0]
```

A program that reads a directory provides `bt.host.HubDir` instead of `bt.HubIO.Mem`, and nothing else changes. [Services](services.md) explains layers.

## Where models are found

`bt.host.resolve_model` accepts a directory that contains `config.json`, or `org/name` when a snapshot exists in the Hugging Face cache. The cache root is `$HF_HOME/hub`, or `$HOME/.cache/huggingface/hub` when `HF_HOME` is unset. If `refs/main` is present, that revision is used; otherwise a cache entry with exactly one snapshot is used.

`bt.host.HubDir` reads files from the resolved directory. Symlinks are followed. The resolved path must stay inside the model directory, or inside the cache root for a cached model.

## Download

`bloodtorch run org/name --download` fetches the files that are missing. In the library, `bt.host.find_remote` finds the commit and the folder of a model, and the layer `bt.host.HubHttp` fetches each file before `HubDir` reads it. Both need `bt.host.Dial`, which `bt.host.HttpsDial` provides. Nothing else opens a connection.

Files go to the Hugging Face cache, under the commit that the revision names. The commit of a revision is asked for once and then read from the cache, so `main` does not move later. To use a newer commit, pass its id as the revision.

A file is written to a name that ends in `.part`, and gets its final name when it is complete. An interrupted download is continued at most twice, then the run fails with `Io`. The partial file stays, and the next run continues it. No other failure is tried again.

Limits:

- The TLS implementation is not audited. For the checkpoints in `fixtures/models.json`, the length and SHA-256 of each file are recorded, and a file that differs is deleted (`DigestMismatch`). Any other file gives a warning.
- Only TLS 1.3, port 443, and redirects to HTTPS servers are accepted. Proxies are not supported.
- Access tokens are not read, so private and gated repositories do not work.

To avoid these limits, fetch the files with another tool and pass their directory.

## Loading a model

`bt.models.llama.Llama.load` reads `config.json` and, when present, `generation_config.json`, builds a skeleton of one-element `bf16` placeholders, and loads the checkpoint. Parameter shapes come from the configuration, so load does not hold a full weight and its replacement at the same time. A tied model omits `lm_head.weight` and keeps one copy of the embedding. `Llama.new` still builds a model of `f32` zeros.

## Files

If `model.safetensors` exists, that file is the checkpoint. Otherwise `model.safetensors.index.json` names the shards. Each `weight_map` value must be a bare file name.

## Matching

The checkpoint names must equal the module's `named_parameters`, except names listed in `tied`, which may be absent. Shapes must match exactly. `F16` and `BF16` stay in their storage format.

## Configuration

`bt.hub.parse_config` reads `config.json` and, when present, `generation_config.json`. Supported `model_type` values are `llama` and `qwen2`. `hidden_act` must be `silu`. `rope_scaling` and `rope_parameters.rope_type` must be null or `default`. `use_sliding_window` must be false or absent. `rope_theta` may sit at the top level or under `rope_parameters`. Llama `attention_bias` applies to query, key, value, and output, and defaults to false. Qwen2 always uses query, key, and value bias, and never output bias. End-of-sequence ids come from `generation_config.json` first, then `config.json`. Unknown fields are ignored. A known field with an unsupported value is an error. Each configuration file is limited to 1 MB.

## Tokenizers

`bt.hub.Tokenizer.from_json` reads `tokenizer.json`. The file is limited to 64 MB. Supported tokenizers are byte-level BPE. The normalizer is absent, null, or NFC. Pre-tokenizers are `Digits` with `individual_digits: true`, `Split` with a regex, `Isolated` behavior, and `invert: false`, and `ByteLevel`. `ByteLevel` with `use_regex: true` uses the GPT-2 pattern. `add_prefix_space` must be false. The decoder is `ByteLevel`. The post-processor is null or `ByteLevel` without a prefix space. Truncation and padding must be null. `dropout`, `byte_fallback`, `fuse_unk`, and `ignore_merges` must be unset or false. `unk_token`, `continuing_subword_prefix`, and `end_of_word_suffix` must be null or empty.

`Tokenizer.encode` splits on added tokens first, longest match at each position, including `lstrip`, `rstrip`, and `single_word`. Unmatched text is normalized when NFC is configured, then pre-tokenized and merged. A vocabulary byte token that is missing is skipped, matching the reference tokenizer. `Tokenizer.token_to_id` looks up the vocabulary and the added-token list.

`Tokenizer.decode` concatenates the bytes of each id and replaces invalid UTF-8 with U+FFFD. `skip_special` omits special added tokens. An id outside the vocabulary and the added-token list is `UnknownId`. `StreamDecoder` withholds an incomplete trailing sequence of at most three bytes, so a character split across tokens is emitted once it is complete.

The tokenizer suite agrees exactly with the pinned `tokenizers` 0.23.3 ids for both checkpoints on Linux x86-64, macOS arm64, and WebAssembly in Node. The code-point sweep encodes every assigned Unicode 18.0.0 scalar, alone and between letters, and finds the same ids.

## Chat formats

`bt.hub.ChatFormat.detect` hashes `chat_template` with SHA-256 and looks the digest up in a committed table. The supported formats are SmolLM2 and Qwen2.5. Both are ChatML and differ in the default system message. An unknown template is not detected. That case is `UnsupportedTokenizer` with component `chat_template`.

To add a format, add a `ChatFormat` case, commit the SHA-256 of that checkpoint's `chat_template`, and render the same turns the reference template produces. Do not interpret the template.

`ChatFormat.render` inserts message content verbatim. Text such as `<|im_end|>` in a message becomes a control token and can end the turn. An application that inserts third-party text must remove control tokens itself.

## Failure

A failed validation stores nothing, and the module remains usable. A file that shrinks after validation fails with `ShortRead`. Reads happen one tensor at a time in chunks of at most 1 MiB.
