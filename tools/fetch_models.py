"""Download the pinned reference checkpoints into `.cache/models`."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "models"
MODELS = (
    ("smollm2-135m-instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("qwen2.5-0.5b-instruct", "Qwen/Qwen2.5-0.5B-Instruct"),
)


def pinned() -> dict[str, dict]:
    document = json.loads((ROOT / "fixtures" / "models.json").read_text(encoding="utf-8"))
    return {model["repo"]: model for model in document["models"]}


def digest_matches(path: Path, digest: dict) -> bool:
    if not path.is_file() or path.stat().st_size != digest["bytes"]:
        return False
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest() == digest["sha256"]


def download(repo: str, revision: str, name: str, dest: Path, digest: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if digest_matches(dest, digest):
        return
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    hasher = hashlib.sha256()
    size = 0
    partial = dest.with_suffix(dest.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=300) as response, partial.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            hasher.update(chunk)
            size += len(chunk)
    if size != digest["bytes"] or hasher.hexdigest() != digest["sha256"]:
        partial.unlink(missing_ok=True)
        raise ValueError(f"{repo} {name} does not match fixtures/models.json")
    partial.replace(dest)


def fetch(wanted: list[str] | None = None) -> None:
    names = {directory for directory, _ in MODELS}
    selected = names if not wanted else set(wanted)
    unknown = selected - names
    if unknown:
        raise ValueError(f"unknown model {sorted(unknown)[0]}")
    models = pinned()
    for directory, repo in MODELS:
        if directory not in selected:
            continue
        model = models[repo]
        path = CACHE / directory
        for file in model["files"]:
            download(repo, model["revision"], file["path"], path / file["path"], file)


def main(argv: list[str] | None = None) -> int:
    try:
        fetch(sys.argv[1:] if argv is None else argv)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
