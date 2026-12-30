import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
KERNEL = ROOT / "lib" / "ops" / "activation.blood"
SILU = "out[i] = x[i] * (1.0f32 / (1.0f32 + std.f32.exp(-x[i])))"
COMMAND = ["blood", "run", "--release", "bt.bench.parity.main", "--"]


def parity(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*COMMAND, *args], cwd=ROOT, capture_output=True, text=True)


class ParityGate(unittest.TestCase):
    def test_ops_and_lean_pass(self):
        for suite in ("ops", "lean"):
            with self.subTest(suite):
                result = parity(suite)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f"{suite}: ", result.stdout)
                self.assertIn(" failed, ", result.stdout)
                self.assertNotIn(" 0 passed, 0 failed", result.stdout)

    def test_kernel_with_injected_1e3_error_fails(self):
        original = KERNEL.read_text()
        patched = original.replace(SILU, f"{SILU} + 0.001f32", 1)
        self.assertNotEqual(patched, original)
        try:
            KERNEL.write_text(patched)
            result = parity("ops", "--case", "silu/scalar")
        finally:
            KERNEL.write_text(original)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL    silu/scalar: output out is out of tolerance", result.stdout)
        self.assertIn("ops: 0 passed, 1 failed", result.stdout)


if __name__ == "__main__":
    unittest.main()
