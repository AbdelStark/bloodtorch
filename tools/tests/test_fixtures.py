import copy
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fixtures
from trace_format import decode, encode

DIGEST = "0" * 64
VALID = {
    "trace": {
        "schema": "bloodtorch.trace.v1",
        "producer": {"name": "torch", "version": "2.16.0", "platform": "linux-x86_64"},
        "cases": [
            {
                "op": "softmax",
                "case": "row2",
                "attrs": {"dim": -1},
                "inputs": [{"name": "x", "dtype": "f32", "shape": [1, 2], "bits": ["3f800000", "3f800000"]}],
                "outputs": [{"name": "out", "dtype": "bf16", "shape": [2], "bits": ["3f00", "3f00"]}],
            }
        ],
    },
    "fixtures": {
        "schema": "bloodtorch.fixtures.v1",
        "files": [{"path": "ops/add.json", "bytes": 1, "sha256": DIGEST, "producer": "torch 2.16.0", "command": "c"}],
    },
    "tolerances": {
        "schema": "bloodtorch.tolerances.v1",
        "tolerances": [
            {"id": "T-OP", "quantity": "q", "rule": "absolute", "value": 1e-5, "basis": "b"},
            {"id": "T-EXACT", "quantity": "q", "rule": "exact", "basis": "b"},
        ],
    },
    "pending": {
        "schema": "bloodtorch.pending.v1",
        "cases": [{"suite": "lean", "op": "softmax", "case": "2x16"}],
    },
    "bench": {
        "schema": "bloodtorch.bench.v1",
        "protocol": "v0.1",
        "created": "2026-12-30T00:00:00Z",
        "source": {"commit": "0" * 40, "dirty": False},
        "toolchain": {"blood": "0.0.28", "cpu_target": "default", "flags": ["--release"]},
        "target": "aarch64-apple-darwin",
        "host": {"cpu": "c", "cores": 1, "memory_bytes": 1, "os": "o", "runner": "local", "js_engine": None},
        "model": {"repo": "org/name", "revision": "0" * 40, "dtype": "bf16"},
        "results": [
            {
                "name": "decode",
                "params": {"prompt_tokens": 128, "new_tokens": 64},
                "unit": "ms/token",
                "iterations": 5,
                "warmup": 1,
                "batch": 1,
                "samples": 315,
                **dict.fromkeys(["median", "q1", "q3", "min", "max", "p95"], 1.5),
            },
            {"name": "memory", "params": {}, "skipped": "no source for peak memory"},
        ],
    },
    "models": {
        "schema": "bloodtorch.models.v1",
        "models": [
            {
                "repo": "org/name",
                "revision": "0" * 40,
                "license": "apache-2.0",
                "files": [{"path": "config.json", "bytes": 1, "sha256": DIGEST}],
            }
        ],
    },
    "llm": {
        "schema": "bloodtorch.llm.v1",
        "producer": {"name": "transformers", "version": "5.27.1", "platform": "linux-x86_64"},
        "settings": {
            "do_sample": False,
            "repetition_penalty": 1.0,
            "max_new_tokens": 64,
            "attn_implementation": "eager",
            "dtype": "float32",
        },
        "min_gap": 0.01,
        "models": [
            {
                "model": model,
                "hidden_case": "system",
                "tensors": f"{model}.safetensors",
                "prompts": [
                    {
                        "case": category,
                        "category": category,
                        "text": "a",
                        "input_ids": [1],
                        "output_ids": [2],
                        "gap": 0.5,
                        "admitted": True,
                    }
                    for category in (
                        "english",
                        "code",
                        "chinese",
                        "french",
                        "arithmetic",
                        "list",
                        "system",
                        "context",
                    )
                ],
            }
            for model in ("smollm2-135m-instruct", "qwen2.5-0.5b-instruct")
        ],
    },
    "tokenizer-codepoints": {
        "schema": "bloodtorch.tokenizer-codepoints.v1",
        "producer": {"name": "tokenizers", "version": "0.23.3", "platform": "unicode-18.0.0"},
        "unicode": "18.0.0",
        "unicode_data_sha256": DIGEST,
        "assigned": 1,
        "ranges": [{"start": 65, "stop": 65}],
        "reference_sha256": DIGEST,
        "blood_sha256": DIGEST,
        "differences": [],
    },
    "tokenizer": {
        "schema": "bloodtorch.tokenizer.v1",
        "producer": {"name": "tokenizers", "version": "0.23.3", "platform": "linux-x86_64"},
        "unicode": "18.0.0",
        "cases": [
            {
                "case": f"c{i}",
                "categories": ["latin"],
                "text": "a",
                "ids": [
                    {"model": "smollm2-135m-instruct", "ids": [1]},
                    {"model": "qwen2.5-0.5b-instruct", "ids": [2]},
                ],
            }
            for i in range(400)
        ],
    },
    "timings": {
        "schema": "bloodtorch.timings.v1",
        "prefill": {"tokens": 32, "ms": 0.0},
        "decode": {"tokens": 16, "ms": 0.0},
        "layers": [{"name": "layers.0.self_attn", "calls": 48, "ms": 0.0}],
    },
    "events": {
        "schema": "bloodtorch.events.v1",
        "event": "done",
        "reason": "eos",
        "new_tokens": 1,
        "prefill_tokens": 12,
        "prefill_ms": 0.0,
    },
    "llm-protocol": {
        "schema": "bloodtorch.llm-protocol.v1",
        "model": "smollm2-135m-instruct",
        "max_seq": 1024,
        "prefill": [
            {"length": 32, "input_ids": [1]},
            {"length": 128, "input_ids": [1]},
            {"length": 512, "input_ids": [1]},
        ],
        "decode": {
            "prompt_tokens": 128,
            "new_tokens": 64,
            "input_ids": [1] * 128,
            "output_ids": [2] * 64,
        },
    },
}


def changed(name: str, path: list, value) -> dict:
    document = copy.deepcopy(VALID[name])
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return document


class Schemas(unittest.TestCase):
    def test_every_schema_has_a_valid_example(self):
        self.assertEqual({f"{name}.v1" for name in VALID}, {p.stem for p in fixtures.SCHEMAS.glob("*.json")})
        for name, document in VALID.items():
            with self.subTest(name):
                self.assertEqual(fixtures.check_document(document), [])

    def test_invalid_examples_are_rejected(self):
        tensor = ["cases", 0, "inputs", 0]
        cases = {
            "TR-1 uppercase bits": changed("trace", [*tensor, "bits"], ["3F800000", "3f800000"]),
            "TR-1 half-width bits": changed("trace", [*tensor, "bits"], ["3f80", "3f80"]),
            "TR-3 unknown top-level field": changed("trace", ["note"], "x"),
            "TR-3 unknown case field": changed("trace", ["cases", 0, "note"], "x"),
            "unknown schema version": changed("trace", ["schema"], "bloodtorch.trace.v2"),
            "no cases": changed("trace", ["cases"], []),
            "unknown event": changed("events", ["event"], "stop"),
            "fields of another event": changed("events", ["event"], "token"),
            "unknown stop reason": changed("events", ["reason"], "length"),
            "path leaves fixtures": changed("fixtures", ["files", 0, "path"], "../lib/a"),
            "short digest": changed("fixtures", ["files", 0, "sha256"], "00"),
            "unknown rule": changed("tolerances", ["tolerances", 0, "rule"], "ulp"),
            "exact with a value": changed("tolerances", ["tolerances", 1, "value"], 0.1),
            "branch as revision": changed("models", ["models", 0, "revision"], "main"),
            "unknown model field": changed("models", ["models", 0, "note"], "x"),
            "pending case without a suite": changed("pending", ["cases"], [{"op": "a", "case": "b"}]),
            "abbreviated commit": changed("bench", ["source", "commit"], "0000000"),
            "p95 outside decode": changed("bench", ["results", 0, "name"], "prefill"),
            "zero in place of a measurement": changed("bench", ["results", 0, "median"], 0),
            "skipped with a value": changed("bench", ["results", 1, "median"], 1.5),
            "not an object": [],
        }
        del (no_value := copy.deepcopy(VALID["tolerances"]))["tolerances"][0]["value"]
        cases["absolute without a value"] = no_value
        for name, document in cases.items():
            with self.subTest(name):
                self.assertNotEqual(fixtures.check_document(document), [])

    def test_bits_length_must_match_shape(self):
        document = changed("trace", ["cases", 0, "inputs", 0, "bits"], ["3f800000"])
        self.assertEqual(fixtures.check_document(document), ["softmax/row2/x: shape needs 2 values, bits has 1"])


class Tree(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.trace = json.dumps(VALID["trace"]).encode()
        (self.root / "ops").mkdir()
        (self.root / "ops/softmax.json").write_bytes(self.trace)
        self.write_manifest()

    def write_manifest(self):
        entry = {
            "path": "ops/softmax.json",
            "bytes": len(self.trace),
            "sha256": hashlib.sha256(self.trace).hexdigest(),
            "producer": "torch 2.16.0",
            "command": "c",
        }
        manifest = {"schema": "bloodtorch.fixtures.v1", "files": [entry]}
        (self.root / "manifest.json").write_text(json.dumps(manifest))

    def test_committed_tree_is_valid(self):
        self.assertEqual(fixtures.check_tree(fixtures.ROOT / "fixtures"), [])

    def test_models_document_validates(self):
        document = fixtures.load(fixtures.ROOT / "fixtures" / "models.json")
        self.assertEqual(fixtures.check_document(document), [])
        self.assertEqual(len(document["models"]), 2)
        for model in document["models"]:
            self.assertEqual([file["path"] for file in model["files"]], [
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
            ])

    def test_the_download_pins_are_the_models_document(self):
        document = fixtures.load(fixtures.ROOT / "fixtures" / "models.json")
        want = {
            (f"{model['repo']}@{model['revision']}/{file['path']}", str(file["bytes"]), file["sha256"])
            for model in document["models"]
            for file in model["files"]
        }
        source = (fixtures.ROOT / "host" / "pins.blood").read_text()
        arms = re.findall(r'"(\S+)" => \{\s*\.Some\(Pin \{ bytes: (\d+), sha256: "(\w+)" \}\)', source)
        self.assertEqual(len(arms), source.count("=>") - 1)
        self.assertEqual(set(arms), want)

    def test_header_fixtures_list_the_reference_tensors(self):
        expected = {
            "smollm2-135m-instruct.json": 272,
            "qwen2.5-0.5b-instruct.json": 290,
        }
        headers = fixtures.ROOT / "fixtures" / "headers"
        self.assertEqual({path.name for path in headers.glob("*.json")}, set(expected))
        for name, count in expected.items():
            document = json.loads((headers / name).read_text(encoding="utf-8"))
            tensors = [key for key in document if key != "__metadata__"]
            self.assertEqual(len(tensors), count)

    def test_corrupt_fixtures_cover_st1_to_st7_and_st9(self):
        expected = {
            "st1-short.safetensors",
            "st2-not-object.safetensors",
            "st3-metadata.safetensors",
            "st4-duplicate.safetensors",
            "st5-dtype.safetensors",
            "st6-span.safetensors",
            "st7-gap.safetensors",
            "st9-unsafe-path.json",
        }
        corrupt = fixtures.ROOT / "fixtures" / "corrupt"
        self.assertEqual({path.name for path in corrupt.iterdir() if path.is_file()}, expected)
        tree = fixtures.ROOT / "fixtures"
        present = {path.relative_to(tree).as_posix() for path in tree.rglob("*") if path.is_file()}
        self.assertTrue({f"corrupt/{name}" for name in expected} <= present)
        self.assertEqual(fixtures.check_tree(tree), [])
        copies = [
            fixtures.ROOT / "lib" / "hub" / "reference_headers_tests.blood",
            fixtures.ROOT / "lib" / "models" / "llama_header_tests.blood",
        ]
        for name in ("smollm2-135m-instruct.json", "qwen2.5-0.5b-instruct.json"):
            header = (fixtures.ROOT / "fixtures" / "headers" / name).read_text(encoding="utf-8")
            for path in copies:
                self.assertIn(header, path.read_text(encoding="utf-8"))
        index = (corrupt / "st9-unsafe-path.json").read_text(encoding="utf-8")
        shards = (fixtures.ROOT / "lib" / "hub" / "shards_tests.blood").read_text(encoding="utf-8")
        self.assertIn(index.strip(), shards)

    def test_valid_tree(self):
        self.assertEqual(fixtures.check_tree(self.root), [])

    def test_corrupted_fixture_fails(self):
        (self.root / "ops/softmax.json").write_bytes(self.trace.replace(b"3f00", b"3f01", 1))
        self.assertEqual(
            fixtures.check_tree(self.root), ["ops/softmax.json: content differs from the digest in manifest.json"]
        )

    def test_missing_and_unlisted_files_fail(self):
        (self.root / "ops/softmax.json").rename(self.root / "ops/other.json")
        self.assertEqual(
            fixtures.check_tree(self.root),
            ["ops/softmax.json: listed in manifest.json but missing", "ops/other.json: not listed in manifest.json"],
        )

    def test_record_replaces_one_directory(self):
        for name in ("lean/a.json", "lean/b.json"):
            (self.root / "lean").mkdir(exist_ok=True)
            (self.root / name).write_bytes(self.trace)
            fixtures.record(self.root, "lean", "lean 4.37.0", "emit")
        (self.root / "lean/a.json").unlink()
        fixtures.record(self.root, "lean", "lean 4.37.0", "emit")
        self.assertEqual(fixtures.check_tree(self.root), [])
        listed = [entry["path"] for entry in fixtures.load(self.root / "manifest.json")["files"]]
        self.assertEqual(listed, ["lean/b.json", "ops/softmax.json"])

    def test_nan_is_not_json(self):
        (self.root / "ops/softmax.json").write_bytes(self.trace.replace(b"-1", b"NaN"))
        self.assertEqual(fixtures.check_tree(self.root), ["ops/softmax.json: NaN is not JSON"])

    def test_header_json_is_not_a_schema_document(self):
        header = b'{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        (self.root / "headers").mkdir()
        (self.root / "headers/tiny.json").write_bytes(header)
        fixtures.record(self.root, "headers", "safetensors", "extract")
        self.assertEqual(fixtures.check_tree(self.root), [])
        (self.root / "headers/tiny.json").write_bytes(b"[]")
        fixtures.record(self.root, "headers", "safetensors", "extract")
        self.assertEqual(fixtures.check_tree(self.root), ["headers/tiny.json: header is not a JSON object"])


class Encoding(unittest.TestCase):
    def test_tr1_bits_round_trip(self):
        special = [0x00000000, 0x80000000, 0x00000001, 0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00001, 0x3F800000]
        arrays = {
            "f32": np.array(special, np.uint32).view(np.float32),
            "f16": np.arange(65536, dtype=np.uint16).view(np.float16),
            "bf16": np.arange(65536, dtype=np.uint16),
        }
        for dtype, values in arrays.items():
            with self.subTest(dtype):
                self.assertEqual(decode(encode("x", dtype, values)).tobytes(), values.tobytes())
        self.assertEqual(encode("x", "f32", np.float32([1.0]))["bits"], ["3f800000"])

    def test_tr2_transposed_input_is_row_major(self):
        x = np.arange(6, dtype=np.float32).reshape(2, 3).T
        self.assertFalse(x.flags.c_contiguous)
        tensor = encode("x", "f32", x)
        self.assertEqual(tensor["shape"], [3, 2])
        self.assertEqual(decode({**tensor, "shape": [6]}).tolist(), [0, 3, 1, 4, 2, 5])

    def test_storage_type_must_match(self):
        with self.assertRaises(TypeError):
            encode("x", "f32", np.zeros(1))


if __name__ == "__main__":
    unittest.main()
