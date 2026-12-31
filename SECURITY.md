# Security policy

## Reporting a vulnerability

Report privately through [GitHub private vulnerability reporting](https://github.com/AbdelStark/bloodtorch/security/advisories/new). Do not open a public issue.

Include:

- The version or commit, the platform, and the command or call.
- What happens, and what an attacker gains from it.
- The smallest file that reproduces the problem, when a file is involved. A safetensors header or a `tokenizer.json` fragment is enough. Do not attach model weights.

## Supported versions

Only the latest release receives fixes. Until the first release, that is the `main` branch.

## Scope

Model files are untrusted input: safetensors files and indexes, `config.json`, `tokenizer.json`, and chat templates. A crafted file that causes a trap, an out-of-bounds read, a read outside the model directory, or an allocation far larger than the file is a vulnerability.

Harmful text produced by a model is not. Neither is a defect in the Blood compiler, its standard library, or its TLS package; report those [upstream](https://github.com/anomalyco/blood). [docs/spec/06-security.md](docs/spec/06-security.md) lists the threats considered and the accepted residual risks.

## Fuzzing coverage

The header, shard index, configuration, and tokenizer JSON parsers are fuzzed by mutation of valid seeds. Each execution must return a typed `LoadError` or a value that still satisfies the loader invariants. Native tests also bound heap growth by the input size, including one million executions per target. JSON nested to depth 65 is rejected. `blood test lib/hub --fuzz 60s` runs the four targets on the VM. The scheduled CI job repeats that search. A finding is committed as a seed in `lib/hub/fuzz_tests.blood` and replayed by `TST-4`.
