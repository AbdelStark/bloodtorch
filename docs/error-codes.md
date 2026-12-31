# Error codes

Each library error variant has a stable code of the form `<group>.<variant>`. Hosts add the groups `io`, `usage`, and `internal`. Codes appear in JSON events, wasm errors, and this list. A message is one sentence, then a remedy. Names taken from files are printed with control characters escaped.

The groups below are the types that exist today. Later error types add their codes here and extend the code-list test.

## tensor.shape_mismatch

The operation received two shapes that it cannot use together.

Remedy: pass tensors whose shapes this operation accepts.

## tensor.rank_mismatch

The operation expected a different rank.

Remedy: pass a tensor of the rank this operation accepts.

## tensor.dim_out_of_range

A dimension argument is outside the tensor's rank.

Remedy: pass a dimension in `-rank ..= rank-1`, or `rank` where the operation appends.

## tensor.numel_mismatch

The number of elements does not match the shape.

Remedy: pass data whose length matches the shape.

## tensor.dtype_mismatch

The tensor dtype is not the one the operation accepts.

Remedy: cast the tensor to the dtype this operation accepts.

## tensor.rank_too_large

The rank exceeds the maximum the library stores.

Remedy: use a tensor with fewer dimensions.

## tensor.size_overflow

The product of dimensions does not fit in the element count.

Remedy: use smaller dimensions.

## autograd.not_scalar

`backward` received a loss with more than one element.

Remedy: reduce the loss to one element before calling `backward`.

## autograd.not_recorded

`backward` received a loss that is not on the current tape.

Remedy: compute the loss under recording, and call `backward` before the tape is consumed.

## autograd.node_out_of_range

A tensor belongs to another tape.

Remedy: call `backward` on a loss from the tape that recorded it.

## param.unknown_name

`assign` received a name that is not a parameter of the module.

Remedy: pass a name that `named_parameters` lists.

## param.shape_mismatch

`assign` received a tensor whose shape is not the parameter's shape.

Remedy: pass a tensor whose shape matches the parameter.

## cache.full

`write` was called when the cache already holds `max_seq` positions.

Remedy: open a cache with a larger `max_seq`, or stop generation.

## cache.too_large

The KV cache byte size overflows `u64`, or does not fit the address space.

Remedy: use a smaller `max_seq`, or fewer layers, heads, or head dimensions.

## model.token_out_of_range

A token id is at or above `vocab_size`.

Remedy: pass ids below `vocab_size`.

## model.position_out_of_range

A position is at or above `max_position_embeddings`.

Remedy: pass a position below `max_position_embeddings`.

## model.cache_mismatch

The KV cache shape does not match the model.

Remedy: open the cache with `Llama.kv_shape` for this model.

## model.non_finite_logits

A logit is NaN or infinite.

Remedy: stop generation and check the loaded weights.

## load.not_found

The source has no file of that name.

Remedy: pass a path to an existing checkpoint file.

## load.io

The host failed to read the file.

Remedy: check that the file is readable, or the connection if it was being downloaded.

## load.short_read

The file ended before the requested bytes were read.

Remedy: pass a complete checkpoint file.

## load.digest_mismatch

A downloaded file of a pinned checkpoint does not have the recorded SHA-256. The file was deleted.

Remedy: try again, or download the checkpoint with another tool and pass its directory.

## load.header_too_large

The safetensors header is longer than 100 MB.

Remedy: pass a safetensors file whose header is at most 100000000 bytes.

## load.bad_header

The header is not a valid safetensors JSON object.

Remedy: pass a safetensors file whose header is a JSON object of tensors.

## load.bad_offsets

Tensor offsets are out of range, overlap, leave a gap, or do not match the shape.

Remedy: pass a safetensors file whose tensors pack the data section without gaps.

## load.unsupported_dtype

A tensor dtype is not `F32`, `F16`, or `BF16`.

Remedy: convert the tensor to F32, F16, or BF16.

## load.duplicate_tensor

The same tensor name appears twice.

Remedy: pass a checkpoint whose tensor names are unique.

## load.missing_tensor

A required tensor is missing from the checkpoint.

Remedy: pass a checkpoint that contains every required tensor.

## load.unexpected_tensor

The checkpoint holds a tensor that the module or the shard index does not expect.

Remedy: pass a checkpoint whose tensors match the module and the shard index.

## load.bad_index

The shard index is not a valid `weight_map`.

Remedy: pass a `model.safetensors.index.json` whose `weight_map` names bare shard files.

## load.unsafe_path

A shard name is not a bare file name.

Remedy: use a file name with no directory separators.

## load.shape_mismatch

A checkpoint tensor does not have the shape the module expects.

Remedy: pass a checkpoint whose tensor shapes match the module.

## load.bad_config

The configuration is missing a field, has the wrong type, or is not valid JSON.

Remedy: pass a `config.json` and `generation_config.json` that match the supported Llama and Qwen2 fields.

## load.unsupported_config

A known configuration field has a value this loader does not support.

Remedy: use a Llama or Qwen2 checkpoint whose configuration this loader supports.

## load.bad_tokenizer

The tokenizer vocabulary or merges are invalid.

Remedy: pass a `tokenizer.json` whose vocabulary and merges name known tokens.

## load.unsupported_tokenizer

A tokenizer component or flag is not supported.

Remedy: use a byte-level BPE tokenizer this loader supports.

## tokenize.pattern_budget

The pre-tokenizer pattern exhausted the regex step budget.

Remedy: use a tokenizer whose patterns stay within the regex budget.

## tokenize.unknown_id

A token id is outside the tokenizer vocabulary.

Remedy: pass ids produced by this tokenizer.

## generate.empty_prompt

The prompt contains no tokens.

Remedy: pass a prompt that encodes to at least one token.

## generate.context_overflow

The prompt fills or exceeds `max_seq`.

Remedy: shorten the prompt, or raise `max_seq`.

## generate.bad_sampling

`temperature` is not finite and positive, or `top_p` is outside (0, 1].

Remedy: use a finite temperature above 0 and `top_p` in (0, 1].
