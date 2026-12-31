"""Validate a bench.v1 snapshot and apply the hard budgets of docs/spec/08-performance-budget.md.

Timing regressions are warnings. A missing or malformed snapshot, a dirty tree, or a missed
PB-7, PB-8, or PB-9 limit fails the gate.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS = ROOT / "tools"
MIB = 1024 * 1024
GZIP_BUDGET = int(1.5 * MIB)
NATIVE_SLACK = 64 * MIB
WASM_SLACK = 96 * MIB
WEIGHTS = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": 269060552,
}

sys.path.insert(0, str(TOOLS))


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def load_snapshot(path: Path) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: malformed snapshot: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{path}: malformed snapshot: not an object")
    try:
        from fixtures import check_document
    except ImportError:
        check_document = None
    if check_document is not None:
        problems = check_document(document)
        if problems:
            raise ValueError(f"{path}: malformed snapshot: {problems[0]}")
    elif document.get("schema") != "bloodtorch.bench.v1" or not document.get("results"):
        raise ValueError(f"{path}: malformed snapshot")
    if document.get("source", {}).get("dirty"):
        raise ValueError(f"{path}: snapshot is dirty")
    return document


def result_of(document: dict, name: str, **params: object) -> dict | None:
    for result in document["results"]:
        if result.get("name") != name:
            continue
        got = result.get("params") or {}
        if all(got.get(key) == value for key, value in params.items()):
            return result
    return None


def peak_memory(document: dict) -> float:
    peaks = []
    for stage in ("load", "decode"):
        result = result_of(document, "memory", stage=stage)
        if result is None:
            raise ValueError(f"snapshot is missing memory {stage}")
        if "skipped" in result:
            raise ValueError(f"memory {stage} is skipped: {result['skipped']}")
        peaks.append(float(result["median"]))
    return max(peaks)


def kv_bytes(document: dict) -> float:
    result = result_of(document, "memory", stage="kv")
    if result is None or "skipped" in result or "median" not in result:
        raise ValueError("snapshot is missing KV-cache bytes")
    return float(result["median"])


def weight_bytes(document: dict) -> int:
    model = document.get("model") or {}
    repo = model.get("repo")
    if repo not in WEIGHTS:
        raise ValueError(f"no PB-7 weight size for {repo!r}")
    return WEIGHTS[repo]


def check_pb7(document: dict) -> None:
    wasm = document.get("target") == "wasm32-unknown-unknown" or document.get("host", {}).get("js_engine")
    slack = WASM_SLACK if wasm else NATIVE_SLACK
    budget = weight_bytes(document) + kv_bytes(document) + slack
    peak = peak_memory(document)
    if peak > budget:
        kind = "linear memory" if wasm else "peak memory"
        load = result_of(document, "memory", stage="load")
        decode = result_of(document, "memory", stage="decode")
        raise ValueError(
            f"PB-7: {kind} {int(peak)} exceeds {int(budget)} "
            f"(load {int(load['median'])}, decode {int(decode['median'])})"
        )


def check_pb9(document: dict, module: Path | None) -> None:
    gzip_result = result_of(document, "bundle", stage="gzip")
    if gzip_result is not None and "median" in gzip_result and gzip_result["median"] > GZIP_BUDGET:
        raise ValueError(f"PB-9: gzip size {int(gzip_result['median'])} exceeds {GZIP_BUDGET}")
    if module is None:
        if document.get("target") == "wasm32-unknown-unknown" and gzip_result is None:
            raise ValueError("wasm snapshot is missing bundle gzip size")
        return
    packed = subprocess.run(["gzip", "-9", "-c", str(module)], check=True, capture_output=True)
    if len(packed.stdout) > GZIP_BUDGET:
        raise ValueError(f"PB-9: gzip size {len(packed.stdout)} exceeds {GZIP_BUDGET}")


def check_pb8_native() -> None:
    ran = subprocess.run(
        ["blood", "test", "lib", "--release", "-k", "LM-3"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if ran.returncode != 0:
        raise ValueError(f"PB-8: decode allocated after warmup\n{ran.stdout}{ran.stderr}")


def check(path: Path, module: Path | None, native_allocs: bool) -> int:
    try:
        document = load_snapshot(path)
        check_pb7(document)
        check_pb9(document, module)
        if native_allocs:
            check_pb8_native()
    except (OSError, ValueError) as error:
        return fail(str(error))
    print(f"bench gate: {path} is valid")
    return 0


def compare(base: Path, head: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["blood", "run", "--release", "bt.bench.main", "--", "compare", str(base), str(head)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def warn(base: Path, head: Path) -> int:
    try:
        load_snapshot(base)
        load_snapshot(head)
    except ValueError as error:
        return fail(str(error))
    compared = compare(base, head)
    sys.stdout.write(compared.stdout)
    sys.stderr.write(compared.stderr)
    if compared.returncode != 0:
        print("compare skipped: snapshots are not comparable")
        return 0
    warned = False
    for line in compared.stdout.splitlines():
        if line.startswith("regression:"):
            print(f"::warning::{line}")
            warned = True
    if not warned:
        print("compare: no timing regression")
    return 0


def github(url: str) -> dict | list | bytes:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        raise FileNotFoundError("no GitHub token")
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request) as response:
        data = response.read()
        if "application/json" in response.headers.get("Content-Type", ""):
            return json.loads(data)
        return data


def previous(artifact: str, out: Path) -> int:
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not repo:
        print("no previous snapshot: not running in GitHub Actions")
        return 0
    try:
        runs = github(
            f"https://api.github.com/repos/{repo}/actions/workflows/ci.yml/runs"
            "?branch=main&status=success&per_page=10"
        )
        for run in runs.get("workflow_runs", []):
            artifacts = github(f"https://api.github.com/repos/{repo}/actions/runs/{run['id']}/artifacts")
            match = next((item for item in artifacts.get("artifacts", []) if item["name"] == artifact), None)
            if match is None:
                continue
            packed = github(match["archive_download_url"])
            if not isinstance(packed, (bytes, bytearray)):
                continue
            with zipfile.ZipFile(BytesIO(packed)) as archive:
                names = [name for name in archive.namelist() if name.endswith(".json")]
                if not names:
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(archive.read(names[0]))
                print(f"previous snapshot: {artifact} from run {run['id']}")
                return 0
    except (FileNotFoundError, urllib.error.URLError, TimeoutError, KeyError, zipfile.BadZipFile) as error:
        print(f"no previous snapshot: {error}")
        return 0
    print(f"no previous snapshot: {artifact}")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    check_parser = sub.add_parser("check")
    check_parser.add_argument("snapshot", type=Path)
    check_parser.add_argument("--module", type=Path)
    check_parser.add_argument("--native-allocs", action="store_true")
    warn_parser = sub.add_parser("warn")
    warn_parser.add_argument("base", type=Path)
    warn_parser.add_argument("head", type=Path)
    previous_parser = sub.add_parser("previous")
    previous_parser.add_argument("--artifact", required=True)
    previous_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "check":
        return check(args.snapshot, args.module, args.native_allocs)
    if args.command == "warn":
        return warn(args.base, args.head)
    return previous(args.artifact, args.out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
