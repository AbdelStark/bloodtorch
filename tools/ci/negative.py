"""Break a copy of the repository in one way at a time and check that the gate for it fails (RFC-0017).

Each case makes a fresh clone of HEAD, edits it, and runs the commands of the gate. The last command must
fail and print the expected text, so a gate that fails for another reason does not count.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
GOLDEN = "fixtures/ops/silu.json"
UV = ["uv", "run", "--locked", "--directory", "tools", "python"]


@dataclass(frozen=True)
class Case:
    name: str
    edit: Callable[[Path], None]
    commands: list[list[str]]
    expected: str


def replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if old not in text:
        raise SystemExit(f"{path.name} no longer contains {old!r}; update tools/ci/negative.py")
    path.write_text(text.replace(old, new, 1))


def hide_sorry(root: Path) -> None:
    """An unproved lemma below a theorem that looks proved."""
    lemma, _, audit = (root / "tools/ci/negative/HiddenSorry.lean").read_text().partition("#print axioms")
    with open(root / "spec/BloodTorchSpec/Theorems.lean", "a") as theorems:
        theorems.write("\n" + lemma.partition("-/\n")[2])
    with open(root / "spec/BloodTorchSpec/Audit.lean", "a") as printed:
        printed.write("#print axioms" + audit)


def grant_ffi(root: Path) -> None:
    replace(root / "lib/package.blood", "    deps:", '    ffi: Ffi { symbols: ["bt_*"] }\n    deps:')


def flip_bit(root: Path) -> None:
    """Flip the sign of one output of case silu/2x16."""
    path = root / GOLDEN
    case = next(case for case in json.loads(path.read_text())["cases"] if case["case"] == "2x16")
    bits = case["outputs"][0]["bits"][0]
    replace(path, bits, f"{int(bits, 16) ^ 0x80000000:08x}")


def flip_bit_and_record(root: Path) -> None:
    """The same with a new digest, so that only the comparison can find it."""
    flip_bit(root)
    data = (root / GOLDEN).read_bytes()
    manifest = root / "fixtures/manifest.json"
    document = json.loads(manifest.read_text())
    entry = next(entry for entry in document["files"] if f"fixtures/{entry['path']}" == GOLDEN)
    entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest.write_text(json.dumps(document))


def add_import(root: Path) -> None:
    replace(root / "wasm/host.blood", "    fn now_ms()", '    fn extra() -> f64 = "bt_host_extra"\n    fn now_ms()')
    replace(root / "wasm/model.blood", "let started = HostIo.now_ms()", "let started = HostIo.now_ms() + HostIo.extra()")


CASES = [
    Case(
        "spec: hidden sorry",
        hide_sorry,
        [["sh", "-c", "cd spec && lake build"], ["python3", "tools/ci/spec_audit.py"]],
        "looks_proved depends on sorryAx",
    ),
    Case("policy: core manifest with ffi", grant_ffi, [["python3", "tools/ci/policy.py"]], "lib/package.blood: ffi is forbidden"),
    Case("policy: flipped golden bit", flip_bit, [[*UV, "fixtures.py"]], "ops/silu.json"),
    Case(
        "parity: flipped golden bit with its digest",
        flip_bit_and_record,
        [["blood", "run", "--release", "bt.bench.parity.main", "--", "ops", "--case", "silu/2x16"]],
        "FAIL    silu/2x16: output out is out of tolerance",
    ),
    Case("wasm: extra import", add_import, [["node", "wasm/test/parity.mjs"]], "env.bt_host_extra:function"),
]


def problem(case: Case) -> str | None:
    """Why the gate did not catch the case, or None."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "copy"
        subprocess.run(["git", "clone", "--quiet", str(ROOT), str(root)], check=True)
        case.edit(root)
        for position, command in enumerate(case.commands, 1):
            run = subprocess.run(command, cwd=root, capture_output=True, text=True)
            output = run.stdout + run.stderr
            if position < len(case.commands) and run.returncode != 0:
                return f"{' '.join(command)} failed before the gate could judge\n{output}"
    if run.returncode == 0:
        return "the gate passed"
    return None if case.expected in output else f"the gate failed without {case.expected!r}\n{output}"


def main() -> int:
    status = 0
    for case in CASES:
        found = problem(case)
        print(f"{'NOT CAUGHT' if found else 'caught'}  {case.name}" + (f": {found}" if found else ""), flush=True)
        status |= found is not None
    return status


if __name__ == "__main__":
    sys.exit(main())
