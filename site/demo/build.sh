#!/bin/sh
# Builds site/demo/out/bloodtorch-site.wasm from `lib` and the files next to this script.
# Needs the pinned Blood, a Clang with the wasm32 backend and a matching wasm-ld (see docs/development.md).
set -eu

root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R "$root/lib" "$work"
cp "$root/package.lock" "$work"
mkdir "$work/demo"
cp "$root/site/demo/"*.blood "$work/demo"
toolchain=$(sed -n 's/.*toolchain: *"\(.*\)".*/\1/p' "$root/workspace.blood")
printf 'Workspace { members: ["lib", "demo"], toolchain: "%s" }\n' "$toolchain" > "$work/workspace.blood"
mkdir -p "$root/site/demo/out"
cd "$work"
# The other members are gone, and so are their dependencies.
blood pkg lock
blood pkg fetch
blood build bloodtorch_site --target wasm32-unknown-unknown --emit cdylib --release -o "$root/site/demo/out/bloodtorch-site.wasm"
