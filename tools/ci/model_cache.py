"""Print the CI cache key for the pinned reference checkpoints."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def cache_key(models: Path) -> str:
    document = json.loads(models.read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    for model in document["models"]:
        digest.update(model["repo"].encode())
        digest.update(model["revision"].encode())
        for file in model["files"]:
            digest.update(file["path"].encode())
            digest.update(file["sha256"].encode())
            digest.update(str(file["bytes"]).encode())
    return f"models-{digest.hexdigest()}"


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "fixtures" / "models.json"
    print(cache_key(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
