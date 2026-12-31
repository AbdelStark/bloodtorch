import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SNIPPETS = ROOT / "tools" / "snippets.py"
GUIDE = ROOT / "docs" / "guides" / "migration.md"
NAMES = " ".join(
    [
        "bt.zeros",
        "bt.ones",
        "bt.arange",
        "bt.full",
        "bt.tensor",
        "bt.add",
        "bt.sub",
        "bt.mul",
        "bt.matmul",
        "bt.sum",
        "bt.mean",
        "bt.cat",
        "bt.reshape",
        "bt.nn.Linear.new",
        "bt.nn.Embedding.new",
        "bt.nn.RMSNorm.new",
        "bt.nn.LayerNorm.new",
        "bt.nn.functional.linear",
        "bt.nn.functional.softmax",
        "bt.nn.functional.silu",
        "bt.nn.functional.gelu",
        "bt.nn.functional.scaled_dot_product_attention",
        "bt.requires_grad",
        "bt.backward",
        "bt.TensorView.transpose",
        "bt.TensorView.view",
    ]
)


def run_checker(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SNIPPETS), str(path)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


class Snippets(unittest.TestCase):
    def test_migration_guide_pairs_agree(self):
        result = run_checker(GUIDE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("snippets:", result.stdout)

    def test_unpaired_snippet_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.md"
            path.write_text(f"# Guide\n\n{NAMES}\n\n```python\nprint(1)\n```\n")
            result = run_checker(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("pairs", result.stderr)

    def test_mismatched_print_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.md"
            path.write_text(
                f"# Guide\n\n{NAMES}\n\n"
                "```python\nprint(1)\n```\n\n"
                "```blood\n"
                "namespace snippet\n\n"
                "pub fn main() -> u8 needs { std.sys.Stdio } {\n"
                '    try {\n'
                '        std.sys.Stdio.write_out("2\\n")?\n'
                "        0\n"
                "    } catch { _ => 1 }\n"
                "}\n"
                "```\n"
            )
            result = run_checker(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("different results", result.stderr)

    def test_broken_blood_snippet_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "guide.md"
            path.write_text(
                f"# Guide\n\n{NAMES}\n\n"
                "```python\nprint(1)\n```\n\n"
                "```blood\nthis is not a program\n```\n"
            )
            result = run_checker(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("snippets:", result.stderr)
