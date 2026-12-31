import os
import re
import shutil
import subprocess
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


class BufferPoolTraps(unittest.TestCase):
    def run_temp(self, setup: Callable[[Path], str], name: str) -> subprocess.CompletedProcess[str]:
        workspace = (ROOT / "workspace.blood").read_text()
        env = os.environ | {"BLOOD_OFFLINE": "1"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / "lib", root / "lib")
            shutil.copy(ROOT / "package.lock", root)
            members = setup(root)
            (root / "workspace.blood").write_text(re.sub(r"members: \[.*?\]", members, workspace))
            # The other members are gone, and so are their dependencies.
            subprocess.run(["blood", "pkg", "lock", "--offline"], cwd=root, check=True, stdout=subprocess.DEVNULL)
            return subprocess.run(
                ["blood", "test", "--release", "-k", name],
                cwd=root,
                capture_output=True,
                text=True,
                env=env,
            )

    def assert_trap(self, run: subprocess.CompletedProcess[str], needle: str) -> None:
        output = run.stdout + run.stderr
        self.assertEqual(run.returncode, 1, output)
        self.assertIn("blood trap:", output, output)
        self.assertIn(needle, output, output)

    def test_lending_a_slot_twice_traps(self):
        def setup(root: Path) -> str:
            shutil.copytree(ROOT / "tools/ci/traps/lend_twice", root / "lend_twice")
            return 'members: ["lib", "lend_twice"]'

        self.assert_trap(
            self.run_temp(setup, "lending a slot twice traps"),
            "assertion_failed in bt:bt.BufferPool.lend",
        )

    def test_closing_with_a_buffer_still_lent_traps(self):
        def setup(root: Path) -> str:
            shutil.copy(
                ROOT / "tools/ci/traps/close_lent/trap_tests.blood",
                root / "lib/tensor/close_lent_trap_tests.blood",
            )
            return 'members: ["lib"]'

        self.assert_trap(
            self.run_temp(setup, "closing with a buffer still lent traps"),
            "requires_violation in bt:bt.BufferPool.close",
        )


if __name__ == "__main__":
    unittest.main()
