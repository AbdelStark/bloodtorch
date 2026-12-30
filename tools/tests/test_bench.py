import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from fixtures import ROOT, check_document, load


class BenchTest(unittest.TestCase):
    def test_run_writes_a_valid_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "snapshot.json"
            command = ["blood", "run", "--release", "bt.bench.main", "--"]
            subprocess.run([*command, "run", "--out", out], cwd=ROOT, check=True)
            snapshot = load(out)
            self.assertEqual(check_document(snapshot), [])
            self.assertEqual(len(snapshot["results"]), 12)
            for result in snapshot["results"]:
                order = [result[key] for key in ("min", "q1", "median", "q3", "max")]
                self.assertEqual(order, sorted(order))
            pin = (ROOT / "workspace.blood").read_text()
            self.assertIn(f'toolchain: "{snapshot["toolchain"]["blood"]}"', pin)

            compare = subprocess.run([*command, "compare", out, out], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual((compare.returncode, compare.stdout.count("unchanged: ")), (0, 12))
            for wrong in (["--only", "decode"], ["--out"], ["--fast", "1"]):
                usage = subprocess.run([*command, "run", *wrong], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual((usage.returncode, usage.stdout), (2, ""))

            other = copy.deepcopy(snapshot)
            other["host"]["cpu"] = "another"
            changed = Path(directory) / "other.json"
            changed.write_text(json.dumps(other))
            refused = subprocess.run([*command, "compare", out, changed], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual((refused.returncode, refused.stdout), (1, ""))
            self.assertIn("the CPU differs", refused.stderr)

    def test_committed_snapshots_are_valid_and_from_a_clean_tree(self):
        for path in (ROOT / "bench" / "snapshots").glob("*.json"):
            with self.subTest(path.name):
                snapshot = load(path)
                self.assertEqual(check_document(snapshot), [])
                self.assertFalse(snapshot["source"]["dirty"])


if __name__ == "__main__":
    unittest.main()
