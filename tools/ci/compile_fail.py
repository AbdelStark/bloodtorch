"""Check that the compiler refuses each program in tools/ci/negative, for the reason that the program states.

A fixture is a package with `refused.blood`, whose header names a diagnostic code, and `accepted.blood`, the
same program with the mistake corrected. The second shows that nothing else is wrong with the first.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES = ROOT / "tools/ci/negative"
EXPECTED = re.compile(r"^// Must be refused with (\w+)\.$", re.MULTILINE)


def check(fixture: Path, source: str) -> tuple[int, str]:
    """Exit code and output of `blood check` for the library and one source file of a fixture."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / fixture.name).mkdir()
        for name in ("package.blood", source):
            shutil.copy(fixture / name, root / fixture.name)
        shutil.copytree(ROOT / "lib", root / "lib")
        shutil.copy(ROOT / "package.lock", root)
        # Keep the toolchain pin, so that the compiler under test is the one the project uses.
        workspace = (ROOT / "workspace.blood").read_text()
        members = f'members: ["lib", "{fixture.name}"]'
        (root / "workspace.blood").write_text(re.sub(r"members: \[.*?\]", members, workspace))
        # The other members are gone, and so are their dependencies.
        subprocess.run(["blood", "pkg", "lock", "--offline"], cwd=root, check=True, stdout=subprocess.DEVNULL)
        run = subprocess.run(["blood", "check", "--all-errors"], cwd=root, capture_output=True, text=True)
    return run.returncode, run.stdout + run.stderr


def problems(fixture: Path) -> list[str]:
    expected = EXPECTED.findall((fixture / "refused.blood").read_text())
    if len(expected) != 1:
        return [f"{fixture.name}: refused.blood must name one diagnostic code"]
    found = []
    status, output = check(fixture, "refused.blood")
    codes = sorted(set(re.findall(r"\brejected (\w+):", output)))
    if status == 0 or codes != expected:
        found.append(f"{fixture.name}: expected {expected[0]}, got {', '.join(codes) or 'no diagnostic'}\n{output}")
    status, output = check(fixture, "accepted.blood")
    if status != 0:
        found.append(f"{fixture.name}: the corrected copy does not compile\n{output}")
    return found


def main() -> int:
    fixtures = sorted(path.parent for path in FIXTURES.glob("*/package.blood"))
    found = [problem for fixture in fixtures for problem in problems(fixture)]
    if not fixtures:
        found = [f"no fixture in {FIXTURES}"]
    print("\n".join(found) or f"compile_fail: {len(fixtures)} programs refused as expected")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
