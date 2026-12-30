import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import generate
import llm_suite
import tokenizer_suite
from fixtures import ROOT, load

FIXTURES = ROOT / "fixtures"


class Generate(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.copy = Path(directory.name) / "fixtures"
        shutil.copytree(FIXTURES, self.copy)

    def flip(self, path: str, line_start: str) -> None:
        """Change the leading digits of the first value on the first line with this content."""
        file = self.copy / path
        text = file.read_text()
        at = text.index('"bits": ["', text.index(line_start)) + len('"bits": ["')
        file.write_text(text[:at] + ("3e" if text[at : at + 2] != "3e" else "3f") + text[at + 2 :])

    def test_check_finds_a_changed_golden(self):
        self.flip("ops/softmax.json", '"name": "out"')
        problems = generate.check("ops", self.copy)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("ops/softmax.json", problems[0])

    def test_check_finds_a_changed_grad_golden(self):
        self.flip("grads/softmax.json", '"name": "grad_x"')
        problems = generate.check("grads", self.copy)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("grads/softmax.json", problems[0])

    def test_check_finds_a_changed_tokenizer_golden(self):
        path = self.copy / "tokenizer/suite.json"
        document = load(path)
        document["cases"][0]["ids"][0]["ids"] = [0]
        path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        problems = generate.check("tokenizer", self.copy)
        self.assertTrue(any("tokenizer/suite.json" in problem for problem in problems), problems)

    def test_tokenizer_suite_covers_every_listed_category(self):
        document = load(FIXTURES / "tokenizer/suite.json")
        self.assertGreaterEqual(len(document["cases"]), 400)
        self.assertEqual(tokenizer_suite.problems_in(document), [])
        found = {category for case in document["cases"] for category in case["categories"]}
        self.assertTrue(set(tokenizer_suite.CATEGORIES) <= found)

    def test_check_finds_a_changed_tiny_golden(self):
        self.flip("tiny/model.json", '"name": "logits"')
        problems = generate.check("tiny", self.copy)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("tiny/model.json", problems[0])

    def test_grads_on_another_platform_recompute_from_committed_inputs(self):
        path = self.copy / "grads/gelu.json"
        document = load(path)
        document["producer"]["platform"] = "another-platform"
        path.write_text(json.dumps(document), encoding="utf-8")
        self.assertEqual(generate.check("grads", self.copy), [])

    def test_tiny_on_another_platform_recompute_from_committed_weights(self):
        path = self.copy / "tiny/model.json"
        document = load(path)
        document["producer"]["platform"] = "another-platform"
        path.write_text(json.dumps(document), encoding="utf-8")
        self.assertEqual(generate.check("tiny", self.copy), [])

    def test_tiny_on_another_platform_finds_a_changed_golden(self):
        path = self.copy / "tiny/model.json"
        document = load(path)
        document["producer"]["platform"] = "another-platform"
        path.write_text(json.dumps(document), encoding="utf-8")
        self.flip("tiny/model.json", '"name": "logits"')
        problems = generate.check("tiny", self.copy)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("tiny/model.json", problems[0])

    def test_check_finds_a_missing_file(self):
        (self.copy / "ops/silu.json").unlink()
        self.assertEqual(generate.check("ops", self.copy), ["ops: the set of files differs"])

    def test_a_wrong_lean_trace_is_found(self):
        tolerances = FIXTURES / "tolerances.json"
        with torch.no_grad():
            self.assertEqual(generate.lean_problems(self.copy / "lean", tolerances), [])
            self.flip("lean/silu.json", '"name": "out"')
            problems = generate.lean_problems(self.copy / "lean", tolerances)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("silu.json: silu/1x1/out: differs from PyTorch by", problems[0])
        self.assertEqual(len(generate.lean_problems(self.copy / "none", tolerances)), 1)

    def test_every_operation_has_three_shapes_and_each_supported_dtype(self):
        for path in (FIXTURES / "ops").glob("*.json"):
            cases = load(path)["cases"]
            self.assertEqual(len({c["case"] for c in cases}), len(cases), path.name)
            if path.stem.startswith("to_") or path.stem == "rotary_embedding":
                continue
            shapes = {str([t["shape"] for t in c["inputs"]]) + str(c["attrs"].get("ids")) for c in cases}
            self.assertGreaterEqual(len(shapes), 3, path.name)
            # These take f32 only: weights, the operands that may be half precision, are optional or absent.
            if path.stem not in {"layer_norm", "rope", "scaled_dot_product_attention"}:
                dtypes = {t["dtype"] for c in cases for t in c["inputs"]}
                self.assertEqual(dtypes, {"f32", "f16", "bf16"}, path.name)

    def test_llm_suite_records_eight_prompts_and_admission_gaps(self):
        document = load(FIXTURES / "llm/suite.json")
        self.assertEqual(llm_suite.problems_in(document, FIXTURES / "llm"), [])
        self.assertEqual(document["settings"]["do_sample"], False)
        self.assertEqual(document["settings"]["repetition_penalty"], 1.0)
        self.assertEqual(document["settings"]["max_new_tokens"], 64)
        self.assertEqual(document["min_gap"], 0.01)
        for model in document["models"]:
            self.assertEqual([prompt["category"] for prompt in model["prompts"]], list(llm_suite.CATEGORIES))
            admitted = [prompt for prompt in model["prompts"] if prompt["admitted"]]
            self.assertTrue(admitted)
            for prompt in admitted:
                self.assertGreaterEqual(prompt["gap"], 0.01, prompt["case"])
            context = next(prompt for prompt in model["prompts"] if prompt["category"] == "context")
            self.assertEqual(len(context["input_ids"]), 512)

    def test_tiny_models_cover_bias_tie_and_kv_heads(self):
        path = FIXTURES / "tiny/model.json"
        cases = load(path)["cases"]
        names = {c["case"] for c in cases}
        self.assertEqual(len(names), len(cases))
        llama = {
            (c["attrs"]["qkv_bias"], c["attrs"]["tie_word_embeddings"], c["attrs"]["num_key_value_heads"])
            for c in cases
            if c["attrs"]["model_type"] == "llama"
        }
        qwen = {
            (c["attrs"]["tie_word_embeddings"], c["attrs"]["num_key_value_heads"])
            for c in cases
            if c["attrs"]["model_type"] == "qwen2"
        }
        self.assertEqual(llama, set(itertools.product((False, True), (False, True), (1, 2))))
        self.assertEqual(qwen, {(False, 1), (False, 2), (True, 1), (True, 2)})
        probes = list(generate.TINY_PROBES)
        for case in cases:
            self.assertEqual(case["op"], "model")
            self.assertEqual(case["attrs"]["ids"], generate.TINY_IDS)
            self.assertEqual([t["name"] for t in case["outputs"]], probes)
            weights = {t["name"] for t in case["inputs"]}
            self.assertIn("model.embed_tokens.weight", weights)
            self.assertIn("lm_head.weight", weights)
            self.assertTrue(all(t["dtype"] == "f32" for t in case["inputs"] + case["outputs"]))
            for tensor in case["inputs"]:
                if tensor["name"].endswith(("_proj.weight", "_proj.bias")) or (
                    tensor["name"] == "lm_head.weight" and not case["attrs"]["tie_word_embeddings"]
                ):
                    values = generate.from_trace(tensor)
                    self.assertLessEqual(float(values.abs().max()), 0.25, tensor["name"])
            if case["attrs"]["tie_word_embeddings"]:
                embed = next(t for t in case["inputs"] if t["name"] == "model.embed_tokens.weight")
                head = next(t for t in case["inputs"] if t["name"] == "lm_head.weight")
                self.assertEqual(embed["bits"], head["bits"])
            has_q_bias = any(t["name"].endswith("q_proj.bias") for t in case["inputs"])
            has_o_bias = any(t["name"].endswith("o_proj.bias") for t in case["inputs"])
            has_mlp_bias = any(t["name"].endswith("gate_proj.bias") for t in case["inputs"])
            self.assertEqual(has_q_bias, case["attrs"]["qkv_bias"])
            self.assertEqual(has_o_bias, case["attrs"]["o_bias"])
            self.assertEqual(has_mlp_bias, case["attrs"]["mlp_bias"])
        size = sum(p.stat().st_size for p in (FIXTURES / "tiny").glob("*.json"))
        self.assertLess(size, generate.TINY_LIMIT)

    def test_every_grad_operation_has_three_cases(self):
        files = {path.stem: path for path in (FIXTURES / "grads").glob("*.json")}
        self.assertEqual(set(files), set(generate.GRAD_OPS))
        for op, path in files.items():
            cases = load(path)["cases"]
            self.assertGreaterEqual(len(cases), 3, op)
            self.assertEqual(len({c["case"] for c in cases}), len(cases), op)
            for case in cases:
                names = [t["name"] for t in case["inputs"]]
                self.assertIn("upstream", names, case["case"])
                self.assertTrue(all(t["dtype"] == "f32" for t in case["inputs"] + case["outputs"]))
                self.assertTrue(all(t["name"].startswith("grad_") for t in case["outputs"]))

    def test_f16_conversions_agree_with_numpy(self):
        for name, dtype in (("to_f32", np.float32), ("to_f16", np.float16)):
            case = load(FIXTURES / f"ops/{name}.json")["cases"][0]
            x, out = (generate.decode(case[key][0]) for key in ("inputs", "outputs"))
            with np.errstate(over="ignore"):
                np.testing.assert_array_equal(x.astype(dtype), out)


if __name__ == "__main__":
    unittest.main()
