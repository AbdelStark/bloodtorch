import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ci"))
import policy

MANIFEST = """Package {
    name: "bt"
    caps: []
    deps: [
        Dep { name: "regex", source: .Blood, caps: [] }
    ]
}
"""
PIN = "a" * 40


def problems(files: dict[str, str]) -> list[str]:
    return policy.problems({"lib/package.blood": MANIFEST, **files})


class Rules(unittest.TestCase):
    def assert_reported(self, cases: dict[str, tuple[dict, str]]):
        """Each case must produce exactly one problem, which contains the text."""
        for name, (files, text) in cases.items():
            with self.subTest(name):
                found = problems(files)
                self.assertEqual(len(found), 1, found)
                self.assertIn(text, found[0])

    def assert_accepted(self, cases: dict[str, dict]):
        for name, files in cases.items():
            with self.subTest(name):
                self.assertEqual(problems(files), [])

    def test_core_manifest(self):
        path = "lib/package.blood"
        extra = '        Dep { name: "json", source: .Blood }\n    ]'
        self.assert_reported({
            "capability": ({path: MANIFEST.replace("caps: []\n", "caps: [.Fs]\n")}, "caps must be []"),
            "caps omitted, which grants all": ({path: MANIFEST.replace("    caps: []\n", "")}, "caps must be []"),
            "caps commented out": ({path: MANIFEST.replace("    caps", "    // caps")}, "caps must be []"),
            "ffi": ({path: MANIFEST.replace("    deps", "    ffi: Ffi {}\n    deps")}, "ffi is forbidden"),
            "another dependency": ({path: MANIFEST.replace("    ]", extra)}, "deps must be"),
        })

    def test_unsafe(self):
        code = "namespace x\npriv fn f() -> u64 { provide { std.Unsafe } { 1 } }\n"
        self.assert_reported({
            package: ({f"{package}/a.blood": code}, f"{package}/a.blood:2: std.Unsafe")
            for package in policy.PACKAGES
        })
        self.assert_accepted({"mentioned in text": {"wasm/a.blood": '// std.Unsafe\npriv const A: str = "std.Unsafe"\n'}})

    def test_err4_library_does_not_print_or_exit(self):
        self.assert_reported({
            name: ({"lib/ops/a.blood": f"priv fn f() {{ {call} }}\n"}, "ERR-4")
            for name, call in {
                "print": 'std.sys.Stdio.eprintln("x")',
                "exit": "std.os.exit(1)",
                "debug output": "dbg(1)",
            }.items()
        })
        self.assert_accepted({"host package": {"host/a.blood": "priv fn f() { std.os.exit(1) }\n"}})

    def test_module_use(self):
        self.assert_reported({
            "ops uses a tensor": ({"lib/ops/a.blood": "priv fn f(t: bt.Tensor) {}\n"}, "ops may not use bt.Tensor"),
            "nn uses hub": ({"lib/nn/a.blood": "priv fn f(t: bt.hub.Header) {}\n"}, "nn may not use bt.hub.Header"),
            "hub uses a layer": ({"lib/hub/a.blood": "priv fn f(t: bt.nn.Linear) {}\n"}, "hub may not use bt.nn.Linear"),
            "tensor uses tape logic": (
                {"lib/tensor/a.blood": "priv fn f() { bt.autograd.backward_step() }\n"},
                "tensor may not use bt.autograd.backward_step",
            ),
            "more than the declared error": (
                {"lib/tensor/a.blood": "priv fn f(h: bt.hub.Header) {}\n"},
                "tensor may not use bt.hub.Header",
            ),
        })
        self.assert_accepted({
            "downward": {"lib/models/a.blood": "priv fn f(t: bt.nn.Linear, h: bt.hub.Header, x: bt.Tensor) {}\n"},
            "own module": {"lib/ops/a.blood": "namespace bt.ops\npriv fn f() { bt.ops.dot() }\n"},
            "declared pair": {"lib/tensor/a.blood": "priv fn f(n: bt.autograd.NodeId) {}\n"},
            "declared error": {"lib/tensor/a.blood": "priv fn f(e: bt.hub.LoadError) {}\n"},
            "module trait": {"lib/hub/a.blood": "priv fn f<M: bt.nn.Module>(m: M) {}\n"},
            "test file": {"lib/ops/a_tests.blood": "priv fn f(t: bt.Tensor) {}\n"},
        })

    def test_visibility(self):
        self.assert_reported({
            "function": ({"cli/a.blood": "fn f() {}\n"}, "item f is neither pub nor priv"),
            "derived struct": ({"lib/ops/a.blood": "@derive(Copy) struct S {}\n"}, "item S is neither"),
        })
        self.assert_accepted({
            "service operation": {"cli/a.blood": "/// Doc.\npub service S {\n    fn f() -> u64\n}\n"},
            "test file": {"cli/a_tests.blood": "fn f() {}\n"},
        })

    def test_ten4_no_public_function_takes_a_mutable_view(self):
        self.assert_reported({
            "one line": ({"host/a.blood": "pub fn f(mut t: bt.TensorView) {}\n"}, "TEN-4: f takes"),
            "several lines": ({"host/a.blood": "pub fn T.g(\n    n: u64,\n    mut t: TensorView,\n) {}\n"}, "host/a.blood:1: TEN-4"),
        })
        self.assert_accepted({
            "read-only": {"host/a.blood": "pub fn f(t: bt.TensorView, mut n: u64) {}\n"},
            "owner": {"host/a.blood": "pub fn f(mut t: bt.Tensor) {}\npriv fn g(t: bt.TensorView) {}\n"},
        })

    def test_api5_public_items_are_documented(self):
        self.assert_reported({
            "function": ({"lib/ops/a.blood": "pub fn f() {}\n"}, "API-5: public item f "),
            "derived struct": ({"lib/ops/a.blood": "@derive(Copy) pub struct S {}\n"}, "API-5: public item S "),
            "linear struct": ({"lib/ops/a.blood": "pub linear struct S {}\n"}, "API-5: public item S "),
            "comment of another item": (
                {"lib/ops/a.blood": "/// Doc.\npub fn f() {}\npub fn T.g() {}\n"},
                "API-5: public item T.g ",
            ),
            "plain comment": ({"lib/ops/a.blood": "// Note.\npub const A: u64 = 1\n"}, "API-5: public item A "),
        })
        self.assert_accepted({
            "documented": {"lib/ops/a.blood": "/// Doc.\n@derive(Copy)\npub struct S {}\n/// Doc.\npub fn f() {}\n"},
            "private": {"lib/ops/a.blood": "priv fn f() {}\n"},
        })

    def test_actions_are_pinned(self):
        path = ".github/workflows/a.yml"
        self.assert_reported({
            name: ({path: f"steps:\n  - uses: {ref}\n"}, "not pinned")
            for name, ref in {"tag": "actions/checkout@v7", "no version": "a/b", "short digest": "a/b@1234567"}.items()
        })
        self.assert_accepted({
            "digest": {path: f"steps:\n  - uses: actions/checkout@{PIN} # v7\n"},
            "local action": {path: "steps:\n  - uses: ./.github/actions/setup\n"},
        })

    def test_error_codes_match_docs_and_tests(self):
        source = '/// Code.\npub fn TensorError.code(e: TensorError) -> str { "tensor.shape_mismatch" }\n'
        docs = "# Error codes\n\n## tensor.shape_mismatch\n\nShapes differ.\n"
        tests = 'test "codes" { assert "tensor.shape_mismatch" == "tensor.shape_mismatch" }\n'
        self.assert_accepted({
            "complete": {
                "lib/tensor/error.blood": source,
                "docs/error-codes.md": docs,
                "lib/error_codes_tests.blood": tests,
            }
        })
        self.assert_reported({
            "missing docs": ({"lib/tensor/error.blood": source, "lib/error_codes_tests.blood": tests}, "missing"),
            "undocumented": ({
                "lib/tensor/error.blood": source,
                "docs/error-codes.md": "# Error codes\n",
                "lib/error_codes_tests.blood": tests,
            }, "missing tensor.shape_mismatch"),
            "unimplemented": ({
                "docs/error-codes.md": docs,
                "lib/error_codes_tests.blood": tests,
            }, "tensor.shape_mismatch is not implemented"),
            "untested": ({
                "lib/tensor/error.blood": source,
                "docs/error-codes.md": docs,
            }, "lib tests: missing tensor.shape_mismatch"),
        })

    def test_links(self):
        target = {"docs/b.md": "# Title\n## A `b` & C\n## Twice\n## Twice\n"}
        self.assert_reported({
            "missing file": ({"docs/a.md": "[x](c.md)"}, "broken link c.md"),
            "missing heading": ({**target, "docs/a.md": "[x](b.md#nope)"}, "no heading for b.md#nope"),
            "missing heading in the same file": ({"a.md": "# T\n[x](#u)"}, "no heading for #u"),
            "outside the repository": ({"a.md": "[x](../b.md)"}, "broken link ../b.md"),
        })
        self.assert_accepted({
            "heading": {**target, "a.md": "[x](docs/b.md#a-b--c) [y](docs/b.md#twice-1) [z](docs)"},
            "external": {"a.md": "[x](https://example.com/a#b) <mailto:a@b.c>"},
            "code": {"a.md": "`[x](c.md)`\n```\n[x](c.md)\n```\n"},
        })


class Tree(unittest.TestCase):
    def run_policy(self, *args: str) -> int:
        script = policy.ROOT / "tools/ci/policy.py"
        return subprocess.run([sys.executable, script, *args], capture_output=True).returncode

    def test_exit_status(self):
        self.assertEqual(self.run_policy(), 0)
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["git", "init", "-q", directory], check=True)
            self.assertEqual(self.run_policy(directory), 1)

    def test_toolchain_check(self):
        check = policy.ROOT / "tools/ci/check_toolchain.sh"
        unset = {k: v for k, v in os.environ.items() if k != "BLOOD_TOOLCHAIN"}
        self.assertEqual(subprocess.run([check], env=unset, capture_output=True).returncode, 0)
        # Fails whether or not the other release is installed: `blood` refuses one that is missing.
        other = subprocess.run([check], env=unset | {"BLOOD_TOOLCHAIN": "0.0.27"}, capture_output=True, stdin=subprocess.DEVNULL)
        self.assertNotEqual(other.returncode, 0)

    def refusal(self, package: str) -> str:
        """Output of `blood check` for a package in tools/ci/negative, which must be refused."""
        workspace = (policy.ROOT / "workspace.blood").read_text()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(policy.ROOT / "tools/ci/negative" / package, root / package)
            shutil.copytree(policy.ROOT / "lib", root / "lib")
            shutil.copy(policy.ROOT / "package.lock", root)
            # Keep the toolchain pin, so that the compiler under test is the one the project uses.
            members = f'members: ["lib", "{package}"]'
            (root / "workspace.blood").write_text(re.sub(r"members: \[.*?\]", members, workspace))
            run = subprocess.run(["blood", "check"], cwd=root, capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        return run.stdout + run.stderr

    def test_the_library_can_be_fetched(self):
        """Blood refuses a fetched package that declares anything outside its own name."""
        name = re.search(r'name: "([^"]+)"', (policy.ROOT / "lib/package.blood").read_text())[1]
        for path in sorted((policy.ROOT / "lib").rglob("*.blood")):
            for namespace in re.findall(r"^namespace ([\w.]+)", path.read_text(), re.MULTILINE):
                self.assertTrue(f"{namespace}.".startswith(f"{name}."), f"{path}: {namespace}")

    def test_compiler_refuses_unsafe_code_in_the_core(self):
        manifest = (policy.ROOT / "tools/ci/negative/unsafe_core/package.blood").read_text()
        core = (policy.ROOT / "lib/package.blood").read_text()
        self.assertEqual(manifest.replace("unsafe_core", "bt"), core, "the fixture must use the core manifest")
        self.assertIn("service_wiring", self.refusal("unsafe_core"))

    def test_compiler_refuses_a_layout_built_elsewhere(self):
        self.assertIn("privacy_violation", self.refusal("layout_construction"))


if __name__ == "__main__":
    unittest.main()
