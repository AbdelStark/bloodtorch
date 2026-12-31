# Services and layers

A bloodtorch function reaches nothing but its arguments, unless its signature says so. `needs { bt.Rng }` means that the function draws random numbers and that its caller decides where they come from. The caller decides with `provide`, which names a layer for each service. There is no global state to set or to reset.

## The services

| Service | What a function does with it | Layers in the library |
|---|---|---|
| `bt.Device` | Runs kernels | `CpuHost`, `WasmHost` |
| `bt.Autograd` | Records operations for `backward` | `Record`, `NoGrad` |
| `bt.Rng` | Draws numbers for sampling | `Replay(seed)` |
| `bt.HubIO` | Reads the files of a checkpoint | `Mem(files)` |
| `bt.Probe` | Reports the tensors inside a model | `Off`, `Collect` |

A layer cannot change what a kernel computes. `Device` sets the size of a tile, which changes the speed and not the bits.

Layers that touch the machine are not in the library. The package `bloodtorch_host` in `host/` has `HubDir` for a directory, `HubHttp` for a download, `RngLive` for a seed from the system, and `ProbeTime` for timings. [Effects](../effects.md) lists what each public function needs, and [RFC-0005](../rfcs/RFC-0005-services-as-effects.md) has the reasons.

## Choose layers once

The entry point of a program provides the layers, and everything below it only declares what it needs. A test provides others. The code under test does not change:

```blood
namespace demo

priv fn coin_flips(n: u64) -> u64 needs { bt.Rng } {
    let heads: u64 = 0
    for _i in 0..n { if bt.Rng.uniform() < 0.5 { heads += 1 } }
    heads
}

/// Always heads.
priv layer Heads: bt.Rng { fn uniform() -> f32 { 0.0 } }

test "every flip is counted" {
    provide { Heads } { assert coin_flips(5) == 5 }
}

test "a seed gives the same flips again" {
    let first = provide { bt.Rng.Replay(7) } { coin_flips(100) }
    let again = provide { bt.Rng.Replay(7) } { coin_flips(100) }
    assert first == again
}

pub fn main() -> u8 {
    provide { std.sys.Host, bt.Rng.Replay(7) } {
        std.sys.Stdio.write_out("${coin_flips(100)} heads\n") catch { _ => return 1 }
    }
    0
}
```

```text
51 heads
```

`Heads` is a layer that this test needs and nobody else. A layer implements every function of its service, and a mistake in a signature is a compile error.

## Which layer for which test

- **Sampling:** `bt.Rng.Replay(seed)`. The stream depends on the seed alone and is equal on every target.
- **Loading:** `bt.HubIO.Mem(files)`. Write the bytes of a broken file into a map, and expect the error. [Loading](loading.md#from-memory) has an example.
- **Inference:** `bt.Autograd.NoGrad` and `bt.Probe.Off`. Both compile to nothing.
- **The inside of a model:** `bt.Probe.Collect`. It keeps every named tensor, and `bt.ProbeLog.take` returns them.
- **Gradients:** `bt.Autograd.Record`, with a new `provide` for each test, so that no tape is shared.
