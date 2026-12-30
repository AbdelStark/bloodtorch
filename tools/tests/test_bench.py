import copy
import json
import os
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
            self.assertEqual(len(snapshot["results"]), 19)
            self.assertEqual(snapshot["model"]["repo"], "HuggingFaceTB/SmolLM2-135M-Instruct")
            decode = next(result for result in snapshot["results"] if result["name"] == "decode")
            self.assertEqual(decode["samples"], 315)
            self.assertIn("p95", decode)
            for result in snapshot["results"]:
                if "skipped" in result:
                    self.assertNotIn("median", result)
                    continue
                self.assertGreater(result["median"], 0)
                order = [result[key] for key in ("min", "q1", "median", "q3", "max")]
                self.assertEqual(order, sorted(order))
            pin = (ROOT / "workspace.blood").read_text()
            self.assertIn(f'toolchain: "{snapshot["toolchain"]["blood"]}"', pin)

            compare = subprocess.run([*command, "compare", out, out], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual((compare.returncode, compare.stdout.count("unchanged: ")), (0, 19))
            for wrong in (["--only", "bundle"], ["--out"], ["--fast", "1"]):
                usage = subprocess.run([*command, "run", *wrong], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual((usage.returncode, usage.stdout), (2, ""))

            other = copy.deepcopy(snapshot)
            other["host"]["cpu"] = "another"
            changed = Path(directory) / "other.json"
            changed.write_text(json.dumps(other))
            refused = subprocess.run([*command, "compare", out, changed], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual((refused.returncode, refused.stdout), (1, ""))
            self.assertIn("the CPU differs", refused.stderr)

    def test_wrong_golden_exits_1_and_writes_nothing(self):
        protocol = load(ROOT / "fixtures" / "llm" / "protocol.json")
        protocol["decode"]["output_ids"][0] += 1
        with tempfile.TemporaryDirectory() as directory:
            golden = Path(directory) / "protocol.json"
            golden.write_text(json.dumps(protocol))
            out = Path(directory) / "snapshot.json"
            command = ["blood", "run", "--release", "bt.bench.main", "--"]
            env = os.environ.copy()
            env["BLOODTORCH_BENCH_PROTOCOL"] = str(golden)
            run = subprocess.run(
                [*command, "run", "--only", "decode", "--out", out],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(run.returncode, 1)
            self.assertFalse(out.exists())
            self.assertIn("decode ids differ from the golden", run.stderr)

    def test_unavailable_memory_is_skipped_not_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "snapshot.json"
            command = ["blood", "run", "--release", "bt.bench.main", "--"]
            subprocess.run([*command, "run", "--only", "memory", "--out", out], cwd=ROOT, check=True)
            snapshot = load(out)
            self.assertEqual(check_document(snapshot), [])
            memory = [result for result in snapshot["results"] if result["name"] == "memory"]
            self.assertEqual(len(memory), 3)
            for result in memory:
                if "skipped" in result:
                    self.assertNotIn("median", result)
                    self.assertNotEqual(result.get("median"), 0)
                else:
                    self.assertGreater(result["median"], 0)

    def test_committed_snapshots_are_valid_and_from_a_clean_tree(self):
        for path in (ROOT / "bench" / "snapshots").glob("*.json"):
            with self.subTest(path.name):
                snapshot = load(path)
                self.assertEqual(check_document(snapshot), [])
                self.assertFalse(snapshot["source"]["dirty"])


if __name__ == "__main__":
    unittest.main()
