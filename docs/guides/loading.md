# Loading

`bt.hub.load_into` fills a module from a checkpoint directory. The source is a `bt.HubIO` layer. Every file is untrusted: headers, the shard index, and tensor bytes are checked before a tensor is stored.

## Files

If `model.safetensors` exists, that file is the checkpoint. Otherwise `model.safetensors.index.json` names the shards. Each `weight_map` value must be a bare file name.

## Matching

The checkpoint names must equal the module's `named_parameters`, except names listed in `tied`, which may be absent. Shapes must match exactly. `F16` and `BF16` stay in their storage format.

## Failure

A failed validation stores nothing, and the module remains usable. A file that shrinks after validation fails with `ShortRead`. Reads happen one tensor at a time in chunks of at most 1 MiB.
