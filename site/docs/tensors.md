# Tensors

A `bt.Tensor` is a shape and a buffer of `f32`, `f16` or `bf16` values. It has no host access of its own, and it never changes after it was made.

## Make one

```blood
fn first() -> bt.Tensor
    needs { bt.Device, bt.Autograd }
    fails { bt.TensorError }
{
    let x = bt.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])?
    let bias = bt.tensor([10.0, 20.0, 30.0], [3])?
    bt.add(x, bias)?
}
```

`tensor`, `zeros`, `ones`, `full` and `arange` have the names that you expect. They can fail, because a shape can be wrong, so each call has a `?`.

`bt.add` broadcasts as PyTorch does. The bias is added to both rows.

## Look at part of one

`transpose`, `permute`, `narrow` and `unsqueeze` return a `TensorView`. It reads the same buffer with another layout and copies nothing. Functions such as `bt.add` accept a tensor or a view.

The Lean model has a theorem for each of these: if the tensor stays inside its buffer, the view does too.

## Choose a device

`needs { bt.Device }` means that somebody has to provide one:

```blood
fn main_step() -> () fails { bt.TensorError } {
    provide { bt.Device.CpuHost, bt.Autograd.NoGrad } {
        let y = first()?
        assert bt.shape(y) == [2, 3]
    }
}
```

`Device.WasmHost` is the one for browsers. `Autograd.NoGrad` turns recording off for everything inside the block, and `Autograd.Record` turns it on. There is no global switch, so a function cannot change the mode behind your back.

## Half precision

`f16` and `bf16` weights stay in their format in memory. They are widened to `f32` while they are multiplied. `bf16` is stored as bit patterns, because Blood has no such type.

[RFC-0003](../../docs/rfcs/RFC-0003-tensor-dtype-and-views.md) has the full rules.
