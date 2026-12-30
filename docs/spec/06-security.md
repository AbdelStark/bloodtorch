# 06 Security

## Assets and actors

BloodTorch runs on a user's machine or in a user's browser. What must be protected is that machine, its files, and the privacy of prompts. The realistic attacker is the author of a model repository, or someone who can alter a download.

## Trust boundaries

| Input | Trust | Entry point |
|---|---|---|
| Safetensors files, index, `config.json`, `tokenizer.json` | Untrusted | `HubIO`, then parsers in the core |
| Chat template text | Untrusted; compared by digest, never executed | `ChatFormat.detect` |
| Network responses | Untrusted | `HubHttp`, browser `fetch` |
| Generated text | Untrusted | Terminal, page |
| Prompt and command-line arguments | Trusted as the user's own | CLI, page |
| Fixtures and goldens | Trusted after digest check | Parity tool |
| Compiler, `std`, `regex` | Trusted, pinned | Build |

## Threats and responses

| Id | Threat | Response |
|---|---|---|
| SEC-1 | Crafted header causes an out-of-bounds read | Rules ST-1 to ST-7, checked arithmetic, and bounds checks kept in release builds |
| SEC-2 | Small file causes a huge allocation | Sizes are checked against the actual file length before allocating. Header limit 100 MB; `tokenizer.json` limit 64 MB; configuration files 1 MB |
| SEC-3 | Path traversal through shard names or cache symlinks | Rule ST-9; resolved paths must stay in the model or cache root |
| SEC-4 | Hash-flooding with chosen vocabulary strings | `std.SecureMap` for keys read from files |
| SEC-5 | Regex with exponential backtracking in `tokenizer.json` | Step budget in the regex engine, reported as `PatternBudget`; pattern length limit 4 KB |
| SEC-6 | Deeply nested JSON exhausts the stack | Nesting limit of 64 |
| SEC-7 | Code execution from a repository | No Python, no pickle, no template interpreter, no dynamic libraries |
| SEC-8 | Terminal escape sequences in generated text or tensor names | Names are escaped. Generated text written to a terminal has control characters other than newline and tab replaced; piped output is unmodified |
| SEC-9 | Script injection through generated text | Inserted with `textContent`; content security policy |
| SEC-10 | Altered download | HTTPS only; pinned revision and SHA-256 for reference models; warning for others |
| SEC-11 | Compromised build dependency | Exact toolchain pin and lock files, actions pinned by digest, read-only workflow tokens |
| SEC-12 | Memory error from an ownership-checker gap | No unsafe code in the project; upstream gaps accepted as residual risk |

## Prompt content

Chat formatting inserts message content verbatim, as the reference templates do. Text such as `<|im_end|>` in a message becomes a control token and can end the user turn. For a local tool where the user writes the prompt, this is accepted. An application that inserts third-party text must remove control tokens itself. The documentation of `ChatFormat.render` states this, and `Tokenizer` exposes the added-token list for that purpose.

## Unsafe code and capabilities

- The core cannot hold `std.Unsafe` or a host capability; the compiler enforces this ([RFC-0002](../rfcs/RFC-0002-repository-and-package-boundaries.md)).
- `wasm` declares `ffi` for its exports and imports. A source gate forbids `std.Unsafe` there.
- `host` holds file, network, clock, randomness, and environment capabilities. Network access is reachable only through `--download`.

## Transport

The upstream TLS and cryptography packages describe themselves as unaudited and not for production. BloodTorch uses them for one purpose, opt-in download of public files. SHA-256 pinning for reference checkpoints does not depend on TLS. Users with stricter needs download files with another tool and pass a directory.

## Secrets

v0.1 handles none. It does not read access tokens, and gated repositories are unsupported. CI gates need no secrets.

## Browser

- Model files and prompts stay in the browser. The page contacts only its own origin and Hugging Face.
- The page works under a policy that permits scripts from the same origin and WebAssembly compilation only.
- "Clear cache" removes every stored model file.

## Reporting

`SECURITY.md` names GitHub private vulnerability reporting as the channel and the latest release as the supported version. It asks for a minimal file that reproduces the problem.

## Residual risks

- Defects in the compiler or its standard library.
- Unaudited TLS for downloads that have no pinned digest.
- A malicious model can produce harmful or misleading text. The project does not filter output.

## Tests

- Fuzzing of the header, index, configuration, and tokenizer parsers: no trap, and bounded memory.
- One fixture for each of SEC-1 to SEC-6 and SEC-8.
- Browser test: generated text containing `<img onerror>` renders as text and runs nothing.
- Policy gate for unsafe code, capabilities, and action pinning.
