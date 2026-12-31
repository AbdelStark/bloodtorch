"""The documents and pipes of the real `bloodtorch` process, on a small random checkpoint."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fixtures import ROOT, check_document

CONFIG = {
    "model_type": "llama",
    "vocab_size": 256,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-5,
    "hidden_act": "silu",
    "tie_word_embeddings": True,
    "eos_token_id": 999,
}


def byte_alphabet() -> dict[str, int]:
    """The characters that stand for bytes in a GPT-2 vocabulary."""
    direct = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174]
    others = [b for b in range(256) if b not in direct]
    return {chr(b if b in direct else 256 + others.index(b)): b for b in range(256)}


def write_checkpoint(folder: Path):
    shapes = {"model.embed_tokens.weight": (256, 16), "model.norm.weight": (16,)}
    for i in range(2):
        layer = f"model.layers.{i}"
        shapes |= {
            f"{layer}.self_attn.q_proj.weight": (16, 16),
            f"{layer}.self_attn.k_proj.weight": (8, 16),
            f"{layer}.self_attn.v_proj.weight": (8, 16),
            f"{layer}.self_attn.o_proj.weight": (16, 16),
            f"{layer}.mlp.gate_proj.weight": (32, 16),
            f"{layer}.mlp.up_proj.weight": (32, 16),
            f"{layer}.mlp.down_proj.weight": (16, 32),
            f"{layer}.input_layernorm.weight": (16,),
            f"{layer}.post_attention_layernorm.weight": (16,),
        }
    rng = np.random.default_rng(0)
    header, data = {}, b""
    for name, shape in shapes.items():
        raw = rng.normal(0, 0.5, shape).astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    head = json.dumps(header).encode()
    (folder / "model.safetensors").write_bytes(len(head).to_bytes(8, "little") + head + data)
    (folder / "config.json").write_text(json.dumps(CONFIG))
    level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}
    model = {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
             "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False,
             "vocab": byte_alphabet(), "merges": []}  # fmt: skip
    (folder / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": level, "post_processor": None, "decoder": level, "model": model,
    }))  # fmt: skip


class CliOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.dir = Path(cls.folder.name)
        write_checkpoint(cls.dir)
        cls.binary = cls.dir / "bloodtorch"
        build = ["blood", "build", "--release", "bt.cli.main", "-o", str(cls.binary)]
        subprocess.run(build, cwd=ROOT, check=True, capture_output=True, timeout=600)

    def command(self, *more: str) -> list[str]:
        return [str(self.binary), "run", str(self.dir), "--raw", "--prompt", "Hi", "--seed", "1", *more]

    def events(self, *more: str) -> list[dict]:
        done = subprocess.run(self.command("--json", *more), capture_output=True, timeout=60)
        documents = [json.loads(line) for line in done.stdout.splitlines()]
        for document in documents:
            self.assertEqual(check_document(document), [])
        return documents

    def test_events_and_trace_fit_their_schemas(self):
        path = self.dir / "trace.json"
        start, *tokens, end = self.events("--max-new-tokens", "9", "--trace", str(path))
        self.assertEqual((start["event"], start["prompt_tokens"], end["event"]), ("start", 2, "done"))
        self.assertEqual([t["event"] for t in tokens], ["token"] * 9)
        trace = json.loads(path.read_text())
        self.assertEqual(check_document(trace), [])
        # Two prompt tokens and all new tokens but the last go through the model.
        self.assertEqual([c["attrs"]["position"] for c in trace["cases"]], list(range(10)))
        # The logits of a position decide the next token.
        rows = [c["outputs"][-1] for c in trace["cases"][1:]]
        best = [int(np.argmax([np.uint32(int(b, 16)).view(np.float32) for b in row["bits"]])) for row in rows]
        self.assertEqual(best, [t["id"] for t in tokens])

    def test_sampled_and_failed_runs_fit_the_schema(self):
        start = self.events("--temperature", "0.8", "--top-p", "0.9", "--max-new-tokens", "2")[0]
        self.assertEqual(start["sampling"]["kind"], "top_p")
        start, error = self.events("--max-seq", "1")
        self.assertEqual((start["event"], error["code"]), ("start", "generate.context_overflow"))

    def test_a_closed_pipe_ends_quietly(self):
        reader, writer = os.pipe()
        os.close(reader)
        try:
            run = subprocess.run(self.command(), stdout=writer, stderr=subprocess.PIPE, timeout=60)
        finally:
            os.close(writer)
        self.assertEqual((run.returncode, run.stderr), (0, b""))

    def test_a_closed_standard_error_does_not_stop_the_run(self):
        want = subprocess.run(self.command("--max-new-tokens", "9"), capture_output=True, timeout=60)
        reader, writer = os.pipe()
        os.close(reader)
        try:
            command = self.command("--max-new-tokens", "9", "--stats")
            run = subprocess.run(command, stdout=subprocess.PIPE, stderr=writer, timeout=60)
        finally:
            os.close(writer)
        self.assertEqual((run.returncode, run.stdout), (0, want.stdout))


if __name__ == "__main__":
    unittest.main()
