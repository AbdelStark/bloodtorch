import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
GATE = [sys.executable, str(ROOT / "tools" / "ci" / "bench_gate.py")]
WEIGHTS = 269060552
KV = 47185920
NATIVE_BUDGET = WEIGHTS + KV + 64 * 1024 * 1024


def snapshot(**overrides) -> dict:
    document = {
        "schema": "bloodtorch.bench.v1",
        "protocol": "v0.1",
        "created": "2026-12-30T00:00:00Z",
        "source": {"commit": "0" * 40, "dirty": False},
        "toolchain": {"blood": "0.0.28", "cpu_target": "default", "flags": ["--release"]},
        "target": "x86_64-unknown-linux-gnu",
        "host": {
            "cpu": "test",
            "cores": 1,
            "memory_bytes": 1,
            "os": "Linux",
            "runner": "local",
            "js_engine": None,
        },
        "model": {
            "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "revision": "0" * 40,
            "dtype": "bf16",
        },
        "results": [
            measured("memory", {"stage": "load"}, "bytes", 300_000_000),
            measured("memory", {"stage": "decode"}, "bytes", 340_000_000),
            measured("memory", {"stage": "kv"}, "bytes", KV),
            measured(
                "decode",
                {"prompt_tokens": 128, "new_tokens": 64},
                "ms/token",
                10.0,
                q1=9.0,
                q3=11.0,
                p95=12.0,
            ),
        ],
    }
    document.update(overrides)
    return document


def measured(name, params, unit, median, q1=None, q3=None, p95=None) -> dict:
    result = {
        "name": name,
        "params": params,
        "unit": unit,
        "iterations": 1 if name != "decode" else 5,
        "warmup": 0 if name != "decode" else 1,
        "batch": 1,
        "samples": 1 if name != "decode" else 315,
        "median": median,
        "q1": median if q1 is None else q1,
        "q3": median if q3 is None else q3,
        "min": median if q1 is None else q1,
        "max": median if q3 is None else q3,
    }
    if p95 is not None:
        result["p95"] = p95
    return result


def write(directory: Path, name: str, document) -> Path:
    path = directory / name
    path.write_text(document if isinstance(document, str) else json.dumps(document))
    return path


def gate(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.blood' / 'bin'}:{env.get('PATH', '')}"
    return subprocess.run([*GATE, *args], cwd=ROOT, capture_output=True, text=True, env=env)


class BenchGate(unittest.TestCase):
    def test_valid_snapshot_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(Path(directory), "ok.json", snapshot())
            result = gate("check", str(path))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_malformed_snapshot_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write(Path(directory), "bad.json", "{")
            result = gate("check", str(path))
            self.assertEqual(result.returncode, 1)
            self.assertIn("malformed snapshot", result.stderr)

    def test_peak_memory_above_pb7_fails(self):
        document = snapshot()
        document["results"][1]["median"] = NATIVE_BUDGET + 1
        document["results"][1]["max"] = NATIVE_BUDGET + 1
        document["results"][1]["q3"] = NATIVE_BUDGET + 1
        with tempfile.TemporaryDirectory() as directory:
            path = write(Path(directory), "heavy.json", document)
            result = gate("check", str(path))
            self.assertEqual(result.returncode, 1)
            self.assertIn("PB-7", result.stderr)

    def test_module_above_pb9_fails(self):
        document = snapshot()
        document["target"] = "wasm32-unknown-unknown"
        document["host"]["js_engine"] = "Node test"
        document["results"].extend(
            [
                measured("bundle", {"stage": "raw"}, "bytes", 2_000_000),
                measured("bundle", {"stage": "gzip"}, "bytes", 400_000),
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            module = Path(directory) / "bloodtorch.wasm"
            module.write_bytes(os.urandom(2 * 1024 * 1024))
            path = write(Path(directory), "wasm.json", document)
            result = gate("check", str(path), "--module", str(module))
            self.assertEqual(result.returncode, 1)
            self.assertIn("PB-9", result.stderr)

    def test_slower_snapshot_warns_and_passes(self):
        base = snapshot()
        head = copy.deepcopy(base)
        head["results"][3]["median"] = 12.0
        head["results"][3]["q1"] = 11.5
        head["results"][3]["q3"] = 12.5
        head["results"][3]["min"] = 11.5
        head["results"][3]["max"] = 12.5
        head["results"][3]["p95"] = 12.5
        with tempfile.TemporaryDirectory() as directory:
            first = write(Path(directory), "base.json", base)
            second = write(Path(directory), "head.json", head)
            result = gate("warn", str(first), str(second))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("::warning::regression:", result.stdout)
            self.assertIn("decode", result.stdout)


if __name__ == "__main__":
    unittest.main()
