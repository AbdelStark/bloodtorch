# Effects

The services that each public function of the library declares in its `needs` clause. The compiler refuses a call to a service that is not declared, so this is everything a function can reach outside its arguments. A public function that is not listed declares none. [RFC-0005](rfcs/RFC-0005-services-as-effects.md#services) defines the services.

`python3 tools/ci/effects.py --write` generates this file from the code. Do not edit it.

| Function | `needs` |
|---|---|
| `bt.add` | `bt.Device`, `bt.Autograd` |
| `bt.backward` | `bt.Device`, `bt.Autograd` |
| `bt.cat` | `bt.Autograd` |
| `bt.contiguous` | `bt.Autograd` |
| `bt.hub.load_into` | `bt.HubIO` |
| `bt.hub.resolve_shards` | `bt.HubIO` |
| `bt.hub.sha256` | `bt.HubIO` |
| `bt.matmul` | `bt.Device`, `bt.Autograd` |
| `bt.mean` | `bt.Device`, `bt.Autograd` |
| `bt.models.Session.next` | `bt.Device`, `bt.Rng`, `bt.Probe` |
| `bt.models.Session.open` | `bt.Device`, `bt.Probe` |
| `bt.models.llama.Llama.forward` | `bt.Device`, `bt.Autograd`, `bt.Probe` |
| `bt.models.llama.Llama.load` | `bt.HubIO` |
| `bt.models.llama.Llama.prefill` | `bt.Device`, `bt.Probe` |
| `bt.models.llama.Llama.step` | `bt.Device`, `bt.Probe` |
| `bt.models.sample_top_p` | `bt.Rng` |
| `bt.mul` | `bt.Device`, `bt.Autograd` |
| `bt.nn.Embedding.forward` | `bt.Device`, `bt.Autograd` |
| `bt.nn.LayerNorm.forward` | `bt.Device`, `bt.Autograd` |
| `bt.nn.Linear.forward` | `bt.Device`, `bt.Autograd` |
| `bt.nn.Linear.forward_into` | `bt.Device` |
| `bt.nn.RMSNorm.forward` | `bt.Device`, `bt.Autograd` |
| `bt.nn.functional.gelu` | `bt.Device`, `bt.Autograd` |
| `bt.nn.functional.linear` | `bt.Device`, `bt.Autograd` |
| `bt.nn.functional.scaled_dot_product_attention` | `bt.Device`, `bt.Autograd` |
| `bt.nn.functional.silu` | `bt.Device`, `bt.Autograd` |
| `bt.nn.functional.softmax` | `bt.Device`, `bt.Autograd` |
| `bt.requires_grad` | `bt.Autograd` |
| `bt.reshape` | `bt.Autograd` |
| `bt.sub` | `bt.Device`, `bt.Autograd` |
| `bt.sum` | `bt.Device`, `bt.Autograd` |
| `bt.tape_input` | `bt.Autograd` |
