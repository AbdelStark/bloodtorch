# Modules

A layer is a struct that implements [`bt.nn.Module`](../rfcs/RFC-0007-module-protocol.md#trait). The trait lists parameters by dotted name and stores a tensor under a name. `forward` is a method on the concrete type, because trait methods cannot declare effects.

A module needs no registration and no base class. To load a checkpoint into one, see [Loading](loading.md).

## Names

`named_parameters` appends one [`ParamSpec`](../rfcs/RFC-0007-module-protocol.md#trait) per parameter, in declaration order. Names start with the `prefix` the caller passes. A checkpoint key such as `model.layers.0.self_attn.q_proj.weight` is that prefix plus the field names of the modules that own the tensor.

`assign` accepts exactly the names that `named_parameters("")` lists (MOD-1). A wrong name or shape fails with [`ParamError`](../rfcs/RFC-0007-module-protocol.md#trait) and leaves the module unchanged (MOD-2). Segments are separated by `.`. A list field contributes its index: `layers.0.` (MOD-3).

## A composite

A composite implements the trait by delegating. [`child_parameters`](../rfcs/RFC-0007-module-protocol.md#composite-modules) adds the field name and a trailing dot. [`strip_field`](../rfcs/RFC-0007-module-protocol.md#composite-modules) returns the rest of a name when its first segment matches.

```blood
namespace demo

priv struct Block {
    proj: bt.nn.Linear
    layers: Vec<bt.nn.Linear>
}

impl bt.nn.Module for Block {
    fn named_parameters(m: Block, prefix: str, mut out: Vec<bt.nn.ParamSpec>) -> () {
        bt.nn.child_parameters(m.proj, prefix, "proj", mut out)
        for i in 0..m.layers.len() {
            bt.nn.child_parameters(m.layers[i], prefix, "layers.$i", mut out)
        }
    }

    fn assign(mut m: Block, name: str, move t: bt.Tensor) -> () fails { bt.nn.ParamError } {
        if bt.nn.strip_field(name, "proj") is .Some(rest) {
            m.proj.assign(rest, move t)?
            return
        }
        let rest = bt.nn.strip_field(name, "layers") ?? fail .UnknownName { name: name.clone() }
        let parts = rest.split_once(".") catch { NotFound => fail .UnknownName { name: name.clone() } }
        let i = std.num.parse_u64(parts.before) catch {
            std.Malformed | std.Overflow => fail .UnknownName { name: name.clone() }
        }
        if i >= m.layers.len() { fail .UnknownName { name: name.clone() } }
        m.layers[i].assign(parts.after, move t)?
    }
}
```

`Block` with one inner layer then lists `proj.weight`, `proj.bias`, `layers.0.weight`, and `layers.0.bias` when those linears have a bias.

## Linear

[`Linear.new`](../rfcs/RFC-0007-module-protocol.md#layers) fills `weight` of shape `[out_features, in_features]` with zeros, and `bias` of shape `[out_features]` when requested. `forward` is the allocating path: it checks shapes, writes a new tensor, and records when autograd is enabled. `forward_into` writes into caller-owned buffers, allocates nothing, and never records. Both call the same kernel, so their values are equal in bits.

Half-precision weights stay in storage. `forward` and `forward_into` widen them while they multiply (NUM-5).

## Embedding

[`Embedding.new`](../rfcs/RFC-0007-module-protocol.md#layers) fills `weight` of shape `[num_embeddings, embedding_dim]` with zeros. `forward` takes a slice of ids and returns those rows. An id outside the table fails with `DimOutOfRange`. `forward_into` writes one row into caller-owned memory.

## RMSNorm

[`RMSNorm.new`](../rfcs/RFC-0007-module-protocol.md#layers) fills `weight` of shape `[dim]` with zeros. `forward` normalizes each last-dimension row and scales it by `weight`. `forward_into` writes the same values into caller-owned memory.

## LayerNorm

[`LayerNorm.new`](../rfcs/RFC-0007-module-protocol.md#layers) stores `dim` and `eps`. With affine weights it fills `weight` and `bias` of shape `[dim]` with zeros; without them both are absent. `forward` normalizes each last-dimension row to zero mean and unit biased variance.

## RotaryEmbedding

[`RotaryEmbedding.new`](../rfcs/RFC-0007-module-protocol.md#layers) stores `head_dim / 2` inverse frequencies. `at` fills cosine and sine for one position. The second half of each vector repeats the first, matching the split-half layout of the Hugging Face checkpoints.
