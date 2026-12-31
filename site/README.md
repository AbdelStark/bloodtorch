# Website

The source of [abdelstark.github.io/bloodtorch/](https://abdelstark.github.io/bloodtorch/).

```sh
site/demo/build.sh
blood build --target wasm32-unknown-unknown --emit cdylib -o wasm/bloodtorch.wasm --release
node site/build.mjs --serve
```

The first command builds what the front page runs. The second builds the playground module. The third writes the site to `site/dist`, checks every internal link and serves it on http://localhost:4173. It needs Node.js 22 or later and the pinned Blood. `site/build.mjs` builds `site/render`, which turns Markdown into HTML with the first-party `md` package. `site/render` is not a workspace member, so the build selects the release named in `workspace.blood`. Its lock pins `md` to that same tag.

```sh
node site/test.mjs
```

That command rebuilds the site, checks that a missing generated input fails the build, and checks that the proof section says the theorems are about the Lean model. `uv run --locked --directory tools python snippets.py` compiles every Blood snippet in the README, the guides and `docs/`, runs the programs and their tests, and compares the output with the page. In the migration guide it also runs the Python snippet beside each one. `node --test site/test` checks the inference worker, the API reference and the benchmark page. `npm ci --prefix site` installs Playwright. `node site/test/storage.browser.mjs` checks download and local files in headless Chrome. `node site/test/playground.browser.mjs` checks the playground page. `node site/test/engines.browser.mjs` checks the tiny model in Chromium, Firefox, and WebKit.

| Path | Content |
|---|---|
| `site.mjs` | The pages, the menu and the warning on every page |
| `pages/` | The landing page and the playground |
| `api.mjs` | The API reference, made from `blood map lib --sig --docs`. The build fails if a public item has no documentation comment. Internal items are left out |
| `bench.mjs` | The benchmark page: the latest result of each benchmark in `bench/snapshots/` for each target and machine, with its conditions. A dirty snapshot fails the build, and a missing result shows as unavailable |
| `docs/` | Guides. The rest of the documentation comes from `docs/` and the other files that `site.mjs` lists |
| `render/` | The Markdown renderer |
| `assets/`, `js/` | Styles and scripts. Colours, fonts and logos come from `branding/` |

`demo/` holds a two-layer model made of the library's kernels and the snippet of the front page. The build needs Clang and `wasm-ld` with the same major version (`BLOOD_CC`, `BLOOD_WASM_LD`).

The landing page takes proof status from `spec/axioms.txt` and the latest native `matmul` result from `bench/snapshots/`. Each claim names its commit. The build fails if either input is missing.

`build.mjs`, `markdown.mjs`, `assets/base.css`, `assets/docs.css` and `js/docs.mjs` began as the same files in the five projects that the footer lists. This repository now renders Markdown with `md`.
