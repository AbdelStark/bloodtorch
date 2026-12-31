# Playground

The playground runs SmolLM2-135M-Instruct in the browser. A dedicated worker loads the checkpoint, and the page pulls generated text one token at a time. Chat history is out of scope.

## Load

The page reads the pinned revision, size and license from `fixtures/models.json`. The first download starts only after a click. Files stream into the origin private file system and are checked by SHA-256 before first use. If that storage is missing or the quota is exceeded, the page asks for local files.

Local files are `config.json`, `model.safetensors`, `tokenizer.json` and `tokenizer_config.json` from one directory. The worker reads them in slices. Files are never held whole in JavaScript. Chat generation needs the SmolLM2 template in `tokenizer_config.json`.

A browser without WebAssembly SIMD is refused before any download.

## Generate

Controls: model source, prompt, temperature, top-p, maximum tokens, seed, generate, stop, and clear cache. Temperature `0` selects greedy decoding. Top-p applies only when temperature is greater than `0`. An empty seed is drawn and then shown, so the same run can be repeated.

Output is inserted as text, never as HTML. Streamed text and status updates are announced politely. The page shows tokens per second and a table of time per layer from `bloodtorch.timings.v1`.

Clear cache removes every stored model file.

## Tests

`node site/test/playground.browser.mjs` builds the site, serves a tiny checkpoint from this origin, and checks text insertion, keyboard use, seed replay, and a browser accessibility pass. `node site/test/engines.browser.mjs` generates from that tiny checkpoint in headless Chromium, Firefox, and WebKit, through download and local files, and checks that the ids equal a native run. WebKit uses a persistent Playwright context so origin private storage is available. A content security policy violation fails the test. Nightly, `node site/test/engines.browser.mjs --reference` generates eight greedy tokens of SmolLM2-135M-Instruct in Chromium.
