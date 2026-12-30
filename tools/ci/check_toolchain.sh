#!/bin/sh
# Fail unless `blood` is the release pinned in workspace.blood (RFC-0001, Pin).
set -eu
cd "$(dirname "$0")/../.."
pin=$(sed -nE 's/^ *toolchain: "([^"]+)"$/\1/p' workspace.blood)
found=$(blood --version)
case "$found" in
  "blood $pin "*) echo "$found" ;;
  *) echo "expected blood $pin, found $found" >&2; exit 1 ;;
esac
