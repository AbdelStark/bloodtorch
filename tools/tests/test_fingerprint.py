import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = ROOT / "tools" / "ci" / "fingerprint.py"
KERNEL = ROOT / "lib" / "ops" / "matrix.blood"
DOT = """pub fn dot(a: [f32], b: [f32]) -> f32 requires a.len() == b.len() {
    sum_terms(
        a.len(),
        { i => std.simd.f32x4.mul(std.simd.f32x4.load_slice(a, i), std.simd.f32x4.load_slice(b, i)) },
        { i => a[i] * b[i] },
    )
}"""
FMA = """pub fn dot(a: [f32], b: [f32]) -> f32 requires a.len() == b.len() {
    let acc = 0.0f32
    for i in 0..a.len() { acc = std.simd.f32x4.fma(std.simd.f32x4.splat(a[i]), std.simd.f32x4.splat(b[i]), std.simd.f32x4.splat(acc)).to_array()[0] }
    acc
}"""
COMMAND = ["blood", "run", "--release", "bt.bench.parity.main", "--", "fingerprint"]


def fingerprint() -> str:
    result = subprocess.run(COMMAND, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout.strip()


class Fingerprint(unittest.TestCase):
    def test_equal_reports_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("ubuntu", "macos", "wasm"):
                path = root / name
                path.mkdir()
                (path / "fingerprint.txt").write_text("fingerprint 7\n")
            result = subprocess.run(["python3", str(SCRIPT), str(root)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("fingerprint 7", result.stdout)

    def test_unequal_reports_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in (("ubuntu", "1"), ("macos", "1"), ("wasm", "2")):
                path = root / name
                path.mkdir()
                (path / "fingerprint.txt").write_text(f"fingerprint {value}\n")
            result = subprocess.run(["python3", str(SCRIPT), str(root)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("fingerprints differ across targets", result.stdout)

    def test_kernel_patched_to_fma_changes_the_fingerprint(self):
        original = KERNEL.read_text()
        baseline = fingerprint()
        patched = original.replace(DOT, FMA, 1)
        self.assertNotEqual(patched, original)
        try:
            KERNEL.write_text(patched)
            changed = fingerprint()
        finally:
            KERNEL.write_text(original)
        self.assertNotEqual(changed, baseline)
        self.assertEqual(fingerprint(), baseline)


if __name__ == "__main__":
    unittest.main()
