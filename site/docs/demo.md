# The demo

[The mask on the front page](https://abdelstark.github.io/bloodtorch/#attention) is computed in your browser by the kernels of bloodtorch.

> [!NOTE]
> The model has random weights and 32 possible tokens. It was never trained, so neither its attention nor its output means anything. It is there to test the arithmetic.

## What runs

`site/demo/site.blood` is compiled to WebAssembly together with the library. It takes the smallest model that has all parts of a Llama: two layers, four heads that share two sets of keys and values, rotary positions and a gated MLP. This file puts the kernels and layers in order so the page can draw one mask.

The weights come from [`fixtures/lean/model.json`](../../fixtures/lean/model.json), the reference that the Lean model produced.

## How to read the mask

- A row is a token. A lit square is a token that the row looks at, and brighter means more weight.
- The brightest square of each row has the full colour. The exact numbers are in the table below the mask.
- Small dots mark the future. The kernel never visits these positions.
- The red square is the newest token.

Change the ids, add tokens up to sixteen, and pick a layer and a head.

## The comparison

With the ids 3, 1, 4, 1, 5, 9, 2, 6, the page compares the output of the model with the Lean reference and shows the largest difference. With other ids there is no reference, and the page says so.

## The playground

The [playground](../../docs/guides/playground.md) loads SmolLM2-135M-Instruct and generates text. [RFC-0015](../../docs/rfcs/RFC-0015-wasm-abi-and-playground.md) describes it.
