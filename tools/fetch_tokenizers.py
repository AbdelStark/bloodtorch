"""Download the pinned tokenizer.json files into `.cache/models`."""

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


def file_digest(model: dict, name: str) -> dict:
    for file in model["files"]:
        if file["path"] == name:
            return file
    raise FileNotFoundError(f"{model['repo']} does not pin {name}")


def download(repo: str, revision: str, dest: Path, digest: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        data = dest.read_bytes()
        if len(data) == digest["bytes"] and hashlib.sha256(data).hexdigest() == digest["sha256"]:
            return
    url = f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if len(data) != digest["bytes"] or hashlib.sha256(data).hexdigest() != digest["sha256"]:
        raise ValueError(f"{repo} tokenizer.json does not match fixtures/models.json")
    dest.write_bytes(data)


def fetch() -> None:
    models = pinned()
    for directory, repo in MODELS:
        model = models[repo]
        download(repo, model["revision"], CACHE / directory / "tokenizer.json", file_digest(model, "tokenizer.json"))


def main() -> int:
    fetch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
