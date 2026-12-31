#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUIDE = ROOT / "docs/guides/migration.md"
README = ROOT / "README.md"
# A program, and the output that the text shows below it.
PROGRAM = re.compile(r"^```blood\nnamespace (\w+)\n(.*?)^```(?:\n+```text\n(.*?)^```)?", re.MULTILINE | re.DOTALL)
FENCE = re.compile(r"^```(python|blood)\n(.*?)^```", re.MULTILINE | re.DOTALL)
SIGNATURE = re.compile(r"^pub fn ([\w.]+)(?:<[^>]*>)?\((.*)\)")

SHARED = {
    "bt.zeros": ["shape"],
    "bt.ones": ["shape"],
    "bt.arange": ["end"],
    "bt.full": ["shape", "value"],
    "bt.tensor": ["data", "shape"],
    "bt.add": ["a", "b"],
    "bt.sub": ["a", "b"],
    "bt.mul": ["a", "b"],
    "bt.matmul": ["a", "b"],
    "bt.sum": ["a", "dim", "keepdim"],
    "bt.mean": ["a", "dim", "keepdim"],
    "bt.cat": ["parts", "dim"],
    "bt.reshape": ["a", "shape"],
    "bt.nn.Linear.new": ["in_features", "out_features", "bias"],
    "bt.nn.Embedding.new": ["num_embeddings", "embedding_dim"],
    "bt.nn.RMSNorm.new": ["dim", "eps"],
    "bt.nn.LayerNorm.new": ["dim", "eps", "affine"],
    "bt.nn.functional.linear": ["x", "weight", "bias"],
    "bt.nn.functional.softmax": ["x", "dim"],
    "bt.nn.functional.silu": ["x"],
    "bt.nn.functional.gelu": ["x", "approximate"],
    "bt.nn.functional.scaled_dot_product_attention": ["q", "k", "v", "is_causal"],
    "bt.requires_grad": ["t"],
    "bt.backward": ["loss"],
    "bt.TensorView.transpose": ["t", "dim0", "dim1"],
    "bt.TensorView.view": ["t", "shape"],
}


def fail(message: str) -> None:
    print(f"snippets: {message}", file=sys.stderr)
    raise SystemExit(1)


def blocks(text: str) -> list[tuple[str, str]]:
    return [(kind, body) for kind, body in FENCE.findall(text)]


def pairs(found: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if len(found) % 2 != 0:
        fail("a python snippet and a blood snippet must come in pairs")
    out = []
    for i in range(0, len(found), 2):
        left, right = found[i], found[i + 1]
        if left[0] != "python" or right[0] != "blood":
            fail("each pair is a python snippet followed by a blood snippet")
        out.append((left[1], right[1]))
    if not out:
        fail("the migration guide has no snippet pairs")
    return out


def param_names(params: str) -> list[str]:
    names = []
    for part in params.split(","):
        piece = part.strip()
        if not piece:
            continue
        piece = re.sub(r"^(move|mut)\s+", "", piece)
        names.append(piece.split(":", 1)[0].strip())
    return names


def signatures() -> dict[str, list[str]]:
    mapped = subprocess.run(
        ["blood", "map", "lib", "--sig", "--kind", "fn"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if mapped.returncode != 0:
        fail(mapped.stderr.strip() or "blood map failed")
    found: dict[str, list[str]] = {}
    for line in mapped.stdout.splitlines():
        match = SIGNATURE.match(line.strip())
        if match:
            found[match.group(1)] = param_names(match.group(2))
    return found


def check_api(guide: str) -> None:
    found = signatures()
    for name, want in SHARED.items():
        got = found.get(name)
        if got is None:
            fail(f"API-1: {name} is missing from the library")
        if got != want:
            fail(f"API-1: {name} takes {got}, expected {want}")
        if name not in guide:
            fail(f"API-1: {name} is not named in the migration guide")


def run_python(source: str) -> str:
    ran = subprocess.run(
        [sys.executable, "-c", source],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if ran.returncode != 0:
        fail(ran.stderr.strip() or "a python snippet failed")
    return ran.stdout


def write_workspace(root: Path) -> Path:
    shutil.copytree(ROOT / "lib", root / "lib")
    lock = ROOT / "package.lock"
    if lock.exists():
        shutil.copy(lock, root / "package.lock")
    (root / "workspace.blood").write_text(
        'Workspace {\n    members: ["lib", "snippet"]\n    toolchain: "0.0.28"\n}\n'
    )
    snippet = root / "snippet"
    snippet.mkdir()
    (snippet / "package.blood").write_text(
        "Package {\n"
        '    name: "snippet"\n'
        '    entry: "snippet.main"\n'
        "    caps: [.Stdio]\n"
        "    deps: [\n"
        '        Dep { name: "bt", source: .Path { path: "../lib" } }\n'
        "    ]\n"
        "}\n"
    )
    # The other members are gone, and so are their dependencies.
    subprocess.run(["blood", "pkg", "lock", "--offline"], cwd=root, check=True, stdout=subprocess.DEVNULL)
    return snippet


def run_blood(workspace: Path, snippet: Path, source: str) -> str:
    (snippet / "main.blood").write_text(source)
    ran = subprocess.run(
        ["blood", "run", "--release", "--offline", "snippet.main"],
        cwd=workspace,
        check=False,
        capture_output=True,
        text=True,
    )
    if ran.returncode != 0:
        fail(ran.stderr.strip() or ran.stdout.strip() or "a blood snippet failed")
    return ran.stdout


def check_guide(path: Path) -> None:
    text = path.read_text()
    check_api(text)
    matched = pairs(blocks(text))
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        snippet = write_workspace(workspace)
        for index, (python, blood) in enumerate(matched, start=1):
            py_out = run_python(python)
            blood_out = run_blood(workspace, snippet, blood)
            if py_out != blood_out:
                fail(
                    f"pair {index} printed different results\n"
                    f"python:\n{py_out}blood:\n{blood_out}"
                )
            print(f"pair {index} ok")


def check_programs(path: Path) -> None:
    """Runs each program of a page as it is written, and compares the output that the page shows."""
    found = PROGRAM.findall(path.read_text())
    if not found:
        fail(f"{path} has no program")
    with tempfile.TemporaryDirectory() as tmp:
        snippet = write_workspace(Path(tmp))
        for name, source, shown in found:
            printed = run_blood(Path(tmp), snippet, f"namespace snippet\n{source}")
            if shown and printed != shown:
                fail(f"{path}: {name} printed\n{printed}and the page shows\n{shown}")
            print(f"{name} ok")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("guide", nargs="?", default=str(GUIDE))
    args = parser.parse_args()
    path = Path(args.guide)
    if not path.is_file():
        fail(f"{path} is missing")
    check_guide(path)
    check_programs(README)
    print(f"snippets: {path} and {README} ok")


if __name__ == "__main__":
    main()
