# Installation

## The command

Each [release](https://github.com/AbdelStark/bloodtorch/releases) from 0.1.0 on has an archive for Linux x86-64 and one for Apple Silicon with macOS 15 or later. On a Mac:

```sh
name=bloodtorch-0.1.0-aarch64-apple-darwin
curl -fsSLO https://github.com/AbdelStark/bloodtorch/releases/download/v0.1.0/$name.tar.gz
tar -xzf $name.tar.gz
$name/bloodtorch run HuggingFaceTB/SmolLM2-135M-Instruct --download --prompt "What is the capital of France?"
```

On Linux, use `name=bloodtorch-0.1.0-x86_64-unknown-linux-musl`. The binary is static, so the distribution does not matter.

To check that CI built the archive from the tag, run `gh attestation verify $name.tar.gz --repo AbdelStark/bloodtorch`. The macOS binary is not notarized: if you download it with a browser, macOS refuses to start it until you run `xattr -d com.apple.quarantine $name/bloodtorch`.

[Command line](cli.md) describes the options and the output, and [Loading](loading.md#download) what `--download` does.

### From source

You need [Blood](https://github.com/anomalyco/blood) 0.0.28 and a C compiler: Clang 16 or later on Linux, or the Xcode command line tools on a Mac.

```sh
git clone https://github.com/AbdelStark/bloodtorch && cd bloodtorch
blood toolchain install 0.0.28
blood build --release bt.cli.main -o bloodtorch
```

## The library

This needs Blood and a C compiler too. In the directory of your own package:

```sh
blood pkg add github:AbdelStark/bloodtorch@v0.1.0 --path lib --name bt
```

The package is called `bt`, and so is its namespace. It declares no capability, so it can neither open a file nor print. A program that reads a checkpoint from disk gives it a layer that can, as [Services](services.md) explains. The [example in the README](../../README.md#the-api) is a complete program.

Any interface can change before version 1.0. The [changelog](../../CHANGELOG.md) names each change.

## To work on bloodtorch itself

[Development](../development.md) has the other tools and every check that CI runs.
