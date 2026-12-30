<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="branding/logo/lockup-dark.svg">
    <img src="branding/logo/lockup-light.svg" alt="bloodtorch" height="64">
  </picture>
</h1>

A tensor and neural-network inference library written in Blood, with an API that follows PyTorch.

## Status

[Website and documentation](https://abdelstark.github.io/bloodtorch/)

Pre-alpha and under construction. Version 0.1 is meant to load an unmodified Llama- or Qwen2-family checkpoint from Hugging Face and generate text from a prompt, on a native CPU and in a browser. It cannot generate text yet. [docs/roadmap/IMPLEMENTATION.md](docs/roadmap/IMPLEMENTATION.md) lists every unit of work, and [CHANGELOG.md](CHANGELOG.md) what exists.

## Build and test

The workspace pins Blood 0.0.28.

```sh
blood toolchain install 0.0.28
blood check
blood test
```

[docs/development.md](docs/development.md) has the full setup.

## Documents

- [SPEC.md](SPEC.md): the specification and its design decisions
- [CONTRIBUTING.md](CONTRIBUTING.md): how to build, test and propose a change
- [SECURITY.md](SECURITY.md): how to report a vulnerability

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
