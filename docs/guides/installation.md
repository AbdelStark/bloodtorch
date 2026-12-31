# Installation

bloodtorch needs [Blood](https://github.com/anomalyco/blood) 0.0.28 and a C compiler: Clang 16 or later on Linux, or the Xcode command line tools on a Mac. It runs on Linux x86-64 and on Apple Silicon. There are no binaries to download yet, so the command and the library are built from source.

## The command

```sh
git clone https://github.com/AbdelStark/bloodtorch && cd bloodtorch
blood toolchain install 0.0.28
blood build --release bt.cli.main -o bloodtorch
./bloodtorch run HuggingFaceTB/SmolLM2-135M-Instruct --download --prompt "What is the capital of France?"
```

[Command line](cli.md) describes the options and the output, and [Loading](loading.md#download) what `--download` does.

## The library

In the directory of your own package:

```sh
blood pkg add github:AbdelStark/bloodtorch@v0.1.0-alpha.0 --path lib --name bt
```

The package is called `bt`, and so is its namespace. It declares no capability, so it can neither open a file nor print. A program that reads a checkpoint from disk gives it a layer that can, as [Services](services.md) explains. The [example in the README](../../README.md#the-api) is a complete program.

Any interface can change before version 1.0. The [changelog](../../CHANGELOG.md) names each change.

## To work on bloodtorch itself

[Development](../development.md) has the other tools and every check that CI runs.
