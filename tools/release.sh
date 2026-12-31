#!/bin/sh
# Builds dist/bloodtorch-<version>-<target>.tar.gz for this machine (docs/spec/09, Release artifacts).
# Usage: tools/release.sh 0.1.0-alpha.1
set -eu
cd "$(dirname "$0")/.."
version=$1

# Packages carry the version without the pre-release part.
for package in lib host cli wasm bench; do
  grep -q "^    version: \"${version%%-*}\"$" "$package/package.blood" ||
    { echo "$package/package.blood does not have version ${version%%-*}" >&2; exit 1; }
done

toolchain=$(python3 -c 'import os, shutil; print(os.path.dirname(os.path.realpath(shutil.which("blood"))))')
case "$(uname -s)-$(uname -m)" in
  # Static, so that it does not depend on the C library of the distribution. Without AVX2, which is the default.
  Linux-x86_64) target=x86_64-unknown-linux-musl; export BLOOD_CPU=generic ;;
  Darwin-arm64) target=aarch64-apple-darwin ;;
  *) echo "no release for $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac

name=bloodtorch-$version-$target
rm -rf "dist/$name"
mkdir -p "dist/$name/third-party"
blood build bt.cli.main --release --target "$target" -o "dist/$name/bloodtorch"
cp LICENSE-MIT LICENSE-APACHE "dist/$name"
# The binary contains the Blood runtime and standard library, with Unicode data.
cp "$toolchain/LICENSE" "$toolchain/THIRD-PARTY-NOTICES.md" "$toolchain/UNICODE-LICENSE.txt" "dist/$name/third-party"
if [ "$target" = x86_64-unknown-linux-musl ]; then
  cp /usr/share/doc/musl-dev/copyright "dist/$name/third-party/MUSL-LICENSE.txt"
fi
tar -czf "dist/$name.tar.gz" -C dist "$name"
echo "dist/$name.tar.gz"
