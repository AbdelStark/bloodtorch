"""Validate the documents under fixtures/ and the digests in its manifest, or record new digests."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS = ROOT / "docs" / "schemas"
# Edited by hand, so review and the isolation gate protect them instead of a digest.
UNLISTED = {"manifest.json", "tolerances.json", "models.json", "pending.json", "README.md"}


def reject_constant(text: str):
    raise ValueError(f"{text} is not JSON")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def check_document(document) -> list[str]:
    """Problems found in one parsed document. Empty when it is valid."""
    name = document.get("schema") if isinstance(document, dict) else None
    known = {path.stem: path for path in SCHEMAS.glob("*.json")}
    key = name.removeprefix("bloodtorch.") if isinstance(name, str) else None
    if key not in known:
        return [f"unknown schema {name!r}"]
    errors = Draft202012Validator(load(known[key])).iter_errors(document)
    problems = [f"{error.json_path}: {error.message}" for error in errors]
    if key == "trace.v1" and not problems:
        for case in document["cases"]:
            for tensor in case["inputs"] + case["outputs"]:
                want, got = math.prod(tensor["shape"]), len(tensor["bits"])
                if want != got:
                    where = f"{case['op']}/{case['case']}/{tensor['name']}"
                    problems.append(f"{where}: shape needs {want} values, bits has {got}")
    return problems


def is_header(path: Path, fixtures: Path) -> bool:
    relative = path.relative_to(fixtures)
    return relative.parts[:1] == ("headers",)


def is_corrupt(path: Path, fixtures: Path) -> bool:
    relative = path.relative_to(fixtures)
    return relative.parts[:1] == ("corrupt",)


def check_header(path: Path) -> list[str]:
    """A safetensors header is a JSON object of tensors, not a bloodtorch schema document."""
    try:
        document = load(path)
    except ValueError as error:
        return [str(error)]
    if not isinstance(document, dict):
        return ["header is not a JSON object"]
    return []


def check_tree(fixtures: Path) -> list[str]:
    """Problems found in a fixture directory: documents, digests, and unlisted files."""
    problems = []
    for path in sorted(fixtures.rglob("*.json")):
        if is_corrupt(path, fixtures):
            continue
        try:
            found = check_header(path) if is_header(path, fixtures) else check_document(load(path))
        except ValueError as error:
            found = [str(error)]
        problems += [f"{path.relative_to(fixtures)}: {problem}" for problem in found]
    if problems:
        return problems

    listed = set()
    for entry in load(fixtures / "manifest.json")["files"]:
        path = entry["path"]
        if path in listed:
            problems.append(f"{path}: listed twice in manifest.json")
        listed.add(path)
        if not (fixtures / path).is_file():
            problems.append(f"{path}: listed in manifest.json but missing")
            continue
        data = (fixtures / path).read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            problems.append(f"{path}: content differs from the digest in manifest.json")
    present = {p.relative_to(fixtures).as_posix() for p in fixtures.rglob("*") if p.is_file()}
    unlisted = {path for path in present - listed - UNLISTED if not path.startswith("corrupt/")}
    problems += [f"{path}: not listed in manifest.json" for path in sorted(unlisted)]
    return problems


def record(fixtures: Path, directory: str, producer: str, command: str) -> None:
    """Replace the manifest entries of one directory with its current files."""
    manifest = load(fixtures / "manifest.json")
    files = [entry for entry in manifest["files"] if not entry["path"].startswith(f"{directory}/")]
    for path in (fixtures / directory).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            files.append({
                "path": path.relative_to(fixtures).as_posix(),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "producer": producer,
                "command": command,
            })
    manifest["files"] = sorted(files, key=lambda entry: entry["path"])
    (fixtures / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=ROOT / "fixtures")
    parser.add_argument(
        "--record",
        nargs=3,
        metavar=("DIRECTORY", "PRODUCER", "COMMAND"),
        help="first replace the manifest entries of a directory under fixtures/",
    )
    args = parser.parse_args()
    if args.record:
        record(args.fixtures, *args.record)
    problems = check_tree(args.fixtures)
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
