# Loading

`bt.hub.load_into` fills a module from a checkpoint directory. The source is a `bt.HubIO` layer. Every file is untrusted: headers, the shard index, and tensor bytes are checked before a tensor is stored.

## Where models are found

`bt.host.resolve_model` accepts a directory that contains `config.json`, or `org/name` when a snapshot exists in the Hugging Face cache. The cache root is `$HF_HOME/hub`, or `$HOME/.cache/huggingface/hub` when `HF_HOME` is unset. If `refs/main` is present, that revision is used; otherwise a cache entry with exactly one snapshot is used.

`bt.host.HubDir` reads files from the resolved directory. Symlinks are followed. The resolved path must stay inside the model directory, or inside the cache root for a cached model.

`bt.models.llama.Llama.load` reads `config.json` and, when present, `generation_config.json`, builds the skeleton with `Llama.new`, and loads the checkpoint. A tied model omits `lm_head.weight` and keeps one copy of the embedding.

## Files

If `model.safetensors` exists, that file is the checkpoint. Otherwise `model.safetensors.index.json` names the shards. Each `weight_map` value must be a bare file name.

## Matching

The checkpoint names must equal the module's `named_parameters`, except names listed in `tied`, which may be absent. Shapes must match exactly. `F16` and `BF16` stay in their storage format.

## Configuration

`bt.hub.parse_config` reads `config.json` and, when present, `generation_config.json`. Supported `model_type` values are `llama` and `qwen2`. `hidden_act` must be `silu`. `rope_scaling` and `rope_parameters.rope_type` must be null or `default`. `use_sliding_window` must be false or absent. `rope_theta` may sit at the top level or under `rope_parameters`. Llama `attention_bias` applies to query, key, value, and output, and defaults to false. Qwen2 always uses query, key, and value bias, and never output bias. End-of-sequence ids come from `generation_config.json` first, then `config.json`. Unknown fields are ignored. A known field with an unsupported value is an error. Each configuration file is limited to 1 MB.

## Failure

A failed validation stores nothing, and the module remains usable. A file that shrinks after validation fails with `ShortRead`. Reads happen one tensor at a time in chunks of at most 1 MiB.
