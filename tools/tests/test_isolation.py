import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "ci" / "isolation.py"
KERNEL = "lib/ops/linear.blood"
REFERENCE = "lib/ops/reference/linear.blood"
PENDING = "fixtures/pending.json"
TOLERANCES = "fixtures/tolerances.json"


def pending(*cases: str) -> str:
    entries = [{"suite": "ops", "op": "softmax", "case": case} for case in cases]
    return json.dumps({"schema": "bloodtorch.pending.v1", "cases": entries})


def workspace(version: str) -> str:
    return f'Workspace {{\n    members: ["lib"]\n    toolchain: "{version}"\n}}\n'


BASE = {
    KERNEL: "kernel\n" * 20,
    REFERENCE: "reference\n" * 20,
    "lib/nn/linear.blood": "layer",
    "spec/Ops.lean": "spec",
    PENDING: pending("a", "b"),
    TOLERANCES: "{}",
    "workspace.blood": workspace("0.0.28"),
    "docs/a.md": "docs",
}


class Isolation(unittest.TestCase):
    """Each case commits a change on top of BASE and runs the script as CI does."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.repo = Path(directory.name)
        self.git("init", "-q")
        self.commit(BASE)
        self.git("branch", "base")

    def git(self, *args: str):
        identity = {f"GIT_{role}_{key}": "t" for role in ("AUTHOR", "COMMITTER") for key in ("NAME", "EMAIL")}
        env = {**os.environ, **identity, "GIT_CONFIG_GLOBAL": os.devnull}
        subprocess.run(["git", *args], cwd=self.repo, env=env, check=True, capture_output=True)

    def commit(self, files: dict):
        for name, text in files.items():
            path = self.repo / name
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "c")

    def rules(self, files: dict) -> dict[str, str]:
        """Path to rule for every violation the change causes."""
        self.commit(files)
        run = subprocess.run([sys.executable, SCRIPT, "base", "HEAD"], cwd=self.repo, capture_output=True, text=True)
        self.assertEqual(run.stderr, "")
        found = {line.split(": ")[1]: line.split(": ")[0] for line in run.stdout.splitlines() if line.startswith("ISO")}
        self.assertEqual(run.returncode, 1 if found else 0)
        return found

    def test_allowed(self):
        cases = {
            "nothing": {},
            "ISO-1 kernel with other code": {KERNEL: "x", "lib/tensor/a.blood": "x", "lib/nn/linear.blood": "x"},
            "ISO-1 reference with fixtures": {REFERENCE: "x", "spec/Ops.lean": "x", "fixtures/ops/a.json": "x"},
            "ISO-1 rename inside kernels": {KERNEL: None, "lib/ops/moved.blood": BASE[KERNEL]},
            "ISO-2 tolerances with documentation": {TOLERANCES: "x", "docs/b.json": "x", "README.md": "x"},
            "ISO-3 pin alone": {"workspace.blood": workspace("0.0.29"), "package.lock": "x", KERNEL: "x"},
            "ISO-3 workspace member with a reference": {
                "workspace.blood": BASE["workspace.blood"].replace('"lib"', '"lib", "host"'),
                REFERENCE: "x",
            },
        }
        for name, files in cases.items():
            with self.subTest(name):
                self.git("reset", "-q", "--hard", "base")
                self.assertEqual(self.rules(files), {})

    def test_rejected(self):
        moved = "lib/ops/moved.blood"
        cases = {
            "ISO-1 kernel with spec": ({KERNEL: "x", "spec/Ops.lean": "x"}, "ISO-1", {KERNEL, "spec/Ops.lean"}),
            "ISO-1 kernel with fixture": (
                {"lib/tensor/a.blood": "x", "fixtures/ops/a.json": "x"},
                "ISO-1",
                {"lib/tensor/a.blood", "fixtures/ops/a.json"},
            ),
            "ISO-1 rename across the boundary": (
                {REFERENCE: None, moved: BASE[REFERENCE]},
                "ISO-1",
                {REFERENCE, moved},
            ),
            "ISO-1 deleted reference": ({KERNEL: "x", REFERENCE: None}, "ISO-1", {KERNEL, REFERENCE}),
            "ISO-2 tolerances with code": ({TOLERANCES: "x", "cli/a.blood": "x"}, "ISO-2", {"cli/a.blood"}),
            "ISO-3 pin with a reference": (
                {"workspace.blood": workspace("0.0.29"), "spec/Ops.lean": "x"},
                "ISO-3",
                {"spec/Ops.lean"},
            ),
            "ISO-3 removed pin": ({"workspace.blood": "Workspace {}", REFERENCE: "x"}, "ISO-3", {REFERENCE}),
        }
        for name, (files, rule, paths) in cases.items():
            with self.subTest(name):
                self.git("reset", "-q", "--hard", "base")
                self.assertEqual(self.rules(files), dict.fromkeys(paths, rule))

    def test_pending_cases_may_only_be_removed_with_a_kernel(self):
        cases = {
            "removed": (pending("b"), {}),
            "file deleted": (None, {}),
            "added": (pending("a", "b", "c"), dict.fromkeys([KERNEL, PENDING], "ISO-1")),
            "replaced": (pending("c"), dict.fromkeys([KERNEL, PENDING], "ISO-1")),
        }
        for name, (text, expected) in cases.items():
            with self.subTest(name):
                self.git("reset", "-q", "--hard", "base")
                self.assertEqual(self.rules({KERNEL: "x", PENDING: text}), expected)

    def test_changes_made_on_the_base_branch_do_not_count(self):
        self.git("checkout", "-q", "-b", "topic")
        self.commit({KERNEL: "x"})
        self.git("checkout", "-q", "base")
        self.commit({"spec/Ops.lean": "x"})
        self.git("checkout", "-q", "topic")
        self.assertEqual(self.rules({}), {})


if __name__ == "__main__":
    unittest.main()
