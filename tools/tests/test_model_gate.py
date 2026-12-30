import subprocess
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent.parent
KERNEL = ROOT / "lib" / "ops" / "matrix.blood"
LINEAR = "out[i * n + first + j] = dot(row, w[j * k..(j + 1) * k])"
COMMAND = ["blood", "run", "--release", "bt.bench.parity.main", "--"]
CASE = "smollm2-135m-instruct"

sys.path.insert(0, str(ROOT / "tools"))
import fetch_models


def parity(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*COMMAND, *args], cwd=ROOT, capture_output=True, text=True)


class ModelGate(unittest.TestCase):
    def test_smollm2_checkpoint_parity_passes(self):
        result = parity("llm", "--case", CASE)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("llm: ", result.stdout)
        self.assertIn(" failed, ", result.stdout)
        self.assertNotIn(" 0 passed, 0 failed", result.stdout)

    def test_failed_download_fails_the_gate(self):
        missing = ROOT / ".cache" / "models" / CASE / "config.json"
        original = missing.read_bytes()
        try:
            missing.unlink()
            with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
                self.assertEqual(fetch_models.main([CASE]), 1)
            result = parity("llm", "--case", f"{CASE}/hidden")
        finally:
            missing.write_bytes(original)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("not found; download the pinned checkpoint", result.stderr)

    def test_kernel_one_bit_change_in_linear_is_reported(self):
        baseline = parity("llm", "--case", f"{CASE}/hidden")
        self.assertEqual(baseline.returncode, 0, baseline.stdout + baseline.stderr)
        original = KERNEL.read_text()
        patched = original.replace(
            LINEAR,
            "out[i * n + first + j] = std.f32.from_bits(dot(row, w[j * k..(j + 1) * k]).to_bits() ^ 1u32)",
            1,
        )
        self.assertNotEqual(patched, original)
        try:
            KERNEL.write_text(patched)
            result = parity("llm", "--case", f"{CASE}/hidden")
        finally:
            KERNEL.write_text(original)
        before = next(line for line in baseline.stdout.splitlines() if "layers.0.self_attn:" in line)
        after = next(line for line in result.stdout.splitlines() if "layers.0.self_attn:" in line)
        self.assertNotEqual(before, after)
        self.assertNotEqual(result.returncode, 2, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
