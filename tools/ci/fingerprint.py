"""Compare the kernel fingerprints reported by the parity and wasm gates."""

import sys
from pathlib import Path


def read_fingerprint(path: Path) -> str:
    text = path.read_text().strip()
    prefix = "fingerprint "
    if not text.startswith(prefix) or not text[len(prefix):].isdigit():
        raise SystemExit(f"{path}: expected 'fingerprint <u64>', got {text!r}")
    return text[len(prefix):]


def main(root: Path) -> int:
    files = sorted(root.rglob("fingerprint.txt"))
    if len(files) != 3:
        print(f"expected 3 fingerprint reports, found {len(files)}")
        return 1
    values = {path: read_fingerprint(path) for path in files}
    unique = set(values.values())
    for path, value in values.items():
        print(f"{path}: {value}")
    if len(unique) != 1:
        print("fingerprints differ across targets")
        return 1
    print(f"fingerprint {unique.pop()}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
