"""Check the effects of the library (RFC-0005).

1. The `needs` clause of every public function equals the table in docs/effects.md. `--write` generates it.
2. A program that provides `Autograd.NoGrad` contains no code that records. The same program with
   `Autograd.Record` does, which shows that the search would find it.
"""

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TABLE = ROOT / "docs/effects.md"
HEADER = """# Effects

The services that each public function of the library declares in its `needs` clause. The compiler refuses a call to a service that is not declared, so this is everything a function can reach outside its arguments. A public function that is not listed declares none. [RFC-0005](rfcs/RFC-0005-services-as-effects.md#services) defines the services.

`python3 tools/ci/effects.py --write` generates this file from the code. Do not edit it.

| Function | `needs` |
|---|---|
"""
# Functions that build or append a tape entry, and are called only inside `if Autograd.enabled()`.
TAPE = ("bt.append", "bt.tape_copy", "bt.tape_input")


def signatures() -> list[dict]:
    """Every function of the library, as `blood map` describes it."""
    command = ["blood", "map", "lib", "--json", "--sig", "--limit", "1000000"]
    outline = json.loads(subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout)
    return [s for s in outline["sigs"] if s["kind"] == "fn"]


def needs(signature: str) -> list[str]:
    """Services of a signature. `blood map` prints the ones of namespace `bt` without it inside `bt`."""
    clause = re.search(r"\bneeds \{([^}]*)\}", signature)
    names = [name.strip() for name in clause[1].split(",")] if clause else []
    return [name if name.startswith(("bt.", "std.")) else f"bt.{name}" for name in names if name]


def table(sigs: list[dict]) -> str:
    rows = sorted((s["name"], needs(s["sig"])) for s in sigs if s["visibility"] == "pub")
    lines = [f"| `{name}` | {', '.join(f'`{s}`' for s in services)} |\n" for name, services in rows if services]
    return HEADER + "".join(lines)


def table_problems(committed: str, generated: str) -> list[str]:
    changed = difflib.unified_diff(committed.splitlines(), generated.splitlines(), "docs/effects.md", "lib", n=0, lineterm="")
    found = list(changed)
    return found and [*found, "effects: the table differs from the code. If the change is intended, run effects.py --write"]


def symbols(entry: str) -> str:
    """Symbols of the release program with the given entry of tools/ci/no_tape."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        shutil.copytree(ROOT / "tools/ci/no_tape", root / "no_tape")
        shutil.copytree(ROOT / "lib", root / "lib")
        shutil.copy(ROOT / "package.lock", root)
        workspace = (ROOT / "workspace.blood").read_text()
        (root / "workspace.blood").write_text(re.sub(r"members: \[.*?\]", 'members: ["lib", "no_tape"]', workspace))
        # The other members are gone, and so are their dependencies.
        subprocess.run(["blood", "pkg", "lock", "--offline"], cwd=root, check=True, stdout=subprocess.DEVNULL)
        build = ["blood", "build", f"no_tape.{entry}", "--release", "--symbols", "-o", "program"]
        subprocess.run(build, cwd=root, check=True, stdout=subprocess.DEVNULL)
        return subprocess.run(["nm", "program"], cwd=root, check=True, capture_output=True, text=True).stdout


def tape_functions(names: str) -> set[str]:
    """Functions of TAPE among the symbols. A symbol ends in `$bt_<name>`, then `_<type hash>` or `$<hash>`."""
    return {name for name in TAPE if re.search(rf"\$bt_{re.escape(name)}(?:_[0-9a-f]+)?\$", names)}


def tape_problems(no_grad: str, record: str) -> list[str]:
    found = [f"effects: a NoGrad program contains {name}" for name in sorted(tape_functions(no_grad))]
    missing = sorted(set(TAPE) - tape_functions(record))
    return found + [f"effects: {name} is not in the Record program, so its absence proves nothing" for name in missing]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write docs/effects.md and check nothing")
    generated = table(signatures())
    if parser.parse_args().write:
        TABLE.write_text(generated)
        return 0
    found = table_problems(TABLE.read_text(), generated) + tape_problems(symbols("no_grad"), symbols("record"))
    print("\n".join(found) or "effects: the table is current, and NoGrad leaves no tape code")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
