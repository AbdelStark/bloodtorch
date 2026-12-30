"""Generate the PyTorch traces under fixtures/ (RFC-0014, Generators), or check the committed ones."""

import argparse
import itertools
import json
import platform
import sys
import tempfile
import zlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

import compare_traces
from fixtures import ROOT, check_document, load, record
from trace_format import decode, encode

DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}
NAMES = {dtype: name for name, dtype in DTYPES.items()}
PRODUCER = {
    "name": "torch",
    "version": torch.__version__.split("+")[0],
    "platform": f"{sys.platform}-{platform.machine()}",
}
# Operations whose f32 result is exact or correctly rounded, so that it is the same everywhere.
EXACT = {"add", "sub", "mul"}
TIE_MARGIN = 1e-6

Tensors = dict[str, torch.Tensor]


def to_trace(name: str, t: torch.Tensor) -> dict:
    t = t.detach().contiguous()
    values = t.view(torch.uint16) if t.dtype == torch.bfloat16 else t
    return encode(name, NAMES[t.dtype], values.numpy())


def from_trace(tensor: dict) -> torch.Tensor:
    t = torch.from_numpy(decode(tensor).copy())
    return t.view(torch.bfloat16) if tensor["dtype"] == "bf16" else t


def rotary(attrs: dict, head_dim: int) -> LlamaRotaryEmbedding:
    rope = {"rope_type": "default", "rope_theta": float(attrs["theta"])}
    return LlamaRotaryEmbedding(LlamaConfig(hidden_size=head_dim, num_attention_heads=1, rope_parameters=rope))


def cos_sin(attrs: dict, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = rotary(attrs, head_dim)(torch.zeros(1), torch.tensor([[attrs["position"]]]))
    return cos[0, 0], sin[0, 0]


def grouped_query_attention(attrs: dict, i: Tensors) -> torch.Tensor:
    t, heads, kv_heads = i["q"].shape[0], attrs["num_heads"], attrs["num_key_value_heads"]
    q = i["q"].view(t, heads, -1).transpose(0, 1)
    k, v = (i[n].view(t, kv_heads, -1).transpose(0, 1).repeat_interleave(heads // kv_heads, 0) for n in "kv")
    return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(t, -1)


def llama(op: str, attrs: dict, i: Tensors) -> Tensors:
    """Hidden states of the decoder of the Lean specification, computed by transformers."""
    whole = op == "model"
    weights = i if whole else {f"model.layers.0.{name}": t for name, t in i.items() if name != "hidden"}
    config = LlamaConfig(
        vocab_size=len(i["lm_head.weight"]) if whole else 1,
        hidden_size=weights["model.layers.0.input_layernorm.weight"].shape[0],
        intermediate_size=weights["model.layers.0.mlp.gate_proj.weight"].shape[0],
        num_hidden_layers=1 + max(int(name.split(".")[2]) for name in weights if name.startswith("model.layers.")),
        num_attention_heads=attrs["num_attention_heads"],
        num_key_value_heads=attrs["num_key_value_heads"],
        rms_norm_eps=attrs["rms_norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": float(attrs["rope_theta"])},
        attn_implementation="eager",
        bos_token_id=None,
        eos_token_id=None,
    )
    model = LlamaForCausalLM(config).eval()
    model.load_state_dict(weights, strict=whole)
    out: Tensors = {}

    def keep(name: str, module: torch.nn.Module) -> None:
        def hook(_module, _args, result):
            out[name] = (result[0] if isinstance(result, tuple) else result)[0]

        module.register_forward_hook(hook)

    for n, layer in enumerate(model.model.layers):
        name = f"layers.{n}" if whole else "layer"
        keep(name, layer)
        for part in ("input_layernorm", "self_attn", "mlp"):
            keep(f"{name}.{part}", getattr(layer, part))
    if whole:
        keep("embed", model.model.embed_tokens)
        keep("norm", model.model.norm)
        keep("logits", model.lm_head)
        model(torch.tensor([attrs["ids"]]))
    else:
        model.model(inputs_embeds=i["hidden"][None])
    return out


def broadcast_shapes(attrs: dict, i: Tensors) -> torch.Tensor:
    """The table of the Lean specification: one pair of shapes per row, padded in front with `absent`."""

    def result(a: list[float], b: list[float]) -> list[float]:
        a, b = ([int(size) for size in row if size != attrs["absent"]] for row in (a, b))
        try:
            shape = list(torch.broadcast_shapes(a, b))
        except RuntimeError:
            return [attrs["incompatible"]] * width
        return [attrs["absent"]] * (width - len(shape)) + shape

    width = i["a"].shape[1]
    return torch.tensor([result(a, b) for a, b in zip(i["a"].tolist(), i["b"].tolist(), strict=True)], dtype=torch.float32)


def reference(op: str, attrs: dict, i: Tensors) -> Tensors:
    """Outputs of one case according to PyTorch. Covers the cases below and those of the Lean traces."""
    match op:
        case "add" | "sub" | "mul" | "matmul":
            return {"out": getattr(torch, op)(i["a"], i["b"])}
        case "dot":
            return {"out": i["a"] @ i["b"]}
        case "sum" | "mean":
            dim = attrs.get("dim")
            return {"out": getattr(torch, op)(i["x"], dim=dim, keepdim=attrs.get("keepdim", False))}
        case "linear":
            # PyTorch refuses mixed dtypes here. BloodTorch widens the stored weight (NUM-5).
            return {"out": F.linear(i["x"], i["weight"].float(), i.get("bias"))}
        case "softmax":
            return {"out": F.softmax(i["x"], attrs.get("dim", -1))}
        case "silu":
            return {"out": F.silu(i["x"])}
        case "gelu":
            return {"out": F.gelu(i["x"], approximate=attrs["approximate"])}
        case "rms_norm":
            return {"out": F.rms_norm(i["x"], i["x"].shape[-1:], i["weight"].float(), attrs["eps"])}
        case "layer_norm":
            return {"out": F.layer_norm(i["x"], i["x"].shape[-1:], i.get("weight"), i.get("bias"), attrs["eps"])}
        case "embedding":
            return {"out": F.embedding(torch.tensor(attrs["ids"], dtype=torch.int64), i["weight"])}
        case "scaled_dot_product_attention":
            return {"out": F.scaled_dot_product_attention(i["q"], i["k"], i["v"], is_causal=attrs["is_causal"])}
        case "attention":
            return {"out": grouped_query_attention(attrs, i)}
        case "rope":
            cos, sin = cos_sin(attrs, i["x"].shape[-1])
            return {"out": apply_rotary_pos_emb(i["x"], i["x"], cos, sin, unsqueeze_dim=0)[0].reshape(i["x"].shape)}
        case "rotary_frequencies":
            return {"inv_freq": rotary(attrs, attrs["head_dim"]).inv_freq}
        case "rotary_embedding":
            cos, sin = cos_sin(attrs, attrs["head_dim"])
            return {"cos": cos, "sin": sin}
        case "to_f32" | "to_f16" | "to_bf16":
            return {"out": i["x"].to(DTYPES[op.removeprefix("to_")])}
        case "broadcast_shape":
            return {"out": broadcast_shapes(attrs, i)}
        case "model" | "decoder_layer":
            return llama(op, attrs, i)
    raise ValueError(f"no reference for operation {op}")


def near_tie(op: str, attrs: dict, i: Tensors, out: torch.Tensor) -> bool:
    """Whether an error of TIE_MARGIN before the final rounding would change a half-precision output."""
    if out.dtype == torch.float32 or op in EXACT:
        return False
    wide = reference(op, attrs, {name: t.float() for name, t in i.items()})["out"]
    return any(not torch.equal((wide + e).to(out.dtype), out) for e in (-TIE_MARGIN, 0.0, TIE_MARGIN))


def case(op: str, name: str, attrs: dict, **shapes) -> dict:
    """One case with inputs uniform in [-1, 1). A shape is a list, or a pair of a list and a dtype name."""
    for attempt in itertools.count():
        # Seeded by name, so adding a case leaves the others unchanged.
        rng = np.random.default_rng(zlib.crc32(f"{op}/{name}/{attempt}".encode()))
        inputs = {}
        for key, spec in shapes.items():
            shape, dtype = spec if isinstance(spec, tuple) else (spec, "f32")
            inputs[key] = torch.from_numpy(rng.uniform(-1, 1, shape).astype(np.float32)).to(DTYPES[dtype])
        outputs = reference(op, attrs, inputs)
        if not any(near_tie(op, attrs, inputs, t) for t in outputs.values()):
            return document_case(op, name, attrs, inputs, outputs)


def document_case(op: str, name: str, attrs: dict, inputs: Tensors, outputs: Tensors) -> dict:
    return {
        "op": op,
        "case": name,
        "attrs": attrs,
        "inputs": [to_trace(key, t) for key, t in inputs.items()],
        "outputs": [to_trace(key, t) for key, t in outputs.items()],
    }


def label(*shapes: list[int]) -> str:
    return "_".join("x".join(map(str, shape)) or "scalar" for shape in shapes)


def binary_cases(op: str) -> Iterator[dict]:
    for a, b in [([], []), ([2, 3], [2, 3]), ([3, 1], [1, 4]), ([2, 3, 4], [4]), ([1], [2, 1, 5]), ([0, 3], [1, 3])]:
        yield case(op, label(a, b), {}, a=a, b=b)
    for a, b in [("f16", "f16"), ("bf16", "bf16"), ("f16", "bf16"), ("f32", "f16"), ("bf16", "f32")]:
        yield case(op, f"3x1_1x4_{a}_{b}", {}, a=([3, 1], a), b=([1, 4], b))


def matmul_cases() -> Iterator[dict]:
    shapes = [([1, 1], [1, 1]), ([2, 16], [16, 3]), ([3, 17], [17, 5]), ([4, 64], [64, 4]), ([2, 0], [0, 3])]
    vectors = [([5], [5]), ([5], [5, 3]), ([3, 5], [5])]
    batches = [([2, 3, 4], [2, 4, 5]), ([2, 1, 3, 4], [5, 4, 2]), ([3, 4], [2, 4, 5])]
    for a, b in shapes + vectors + batches:
        yield case("matmul", label(a, b), {}, a=a, b=b)
    for a, b in [("f16", "f16"), ("bf16", "bf16")]:
        yield case("matmul", f"3x17_17x5_{a}_{b}", {}, a=([3, 17], a), b=([17, 5], b))


def reduction_cases(op: str) -> Iterator[dict]:
    for shape in ([], [17], [64], [2, 0]):
        yield case(op, f"{label(shape)}_all", {"dim": None, "keepdim": False}, x=shape)
    for dim, keepdim in itertools.product((None, 0, 1, 2, -1), (False, True)):
        name = f"2x3x4_{'all' if dim is None else dim}{'_keepdim' if keepdim else ''}"
        yield case(op, name, {"dim": dim, "keepdim": keepdim}, x=[2, 3, 4])
    yield case(op, "2x0_1", {"dim": 1, "keepdim": False}, x=[2, 0])
    for dtype in ("f16", "bf16"):
        yield case(op, f"3x17_1_{dtype}", {"dim": 1, "keepdim": False}, x=([3, 17], dtype))


def linear_cases() -> Iterator[dict]:
    for lead, k, n in [([1], 1, 1), ([2], 16, 3), ([2, 3], 17, 5), ([], 64, 4)]:
        for dtype in DTYPES:
            name = f"{label([*lead, k])}_to_{n}_{dtype}"
            yield case("linear", name, {}, x=[*lead, k], weight=([n, k], dtype))
            yield case("linear", f"{name}_bias", {}, x=[*lead, k], weight=([n, k], dtype), bias=[n])


def softmax_cases() -> Iterator[dict]:
    for shape, dim in [([1], 0), ([2, 16], -1), ([2, 3, 4], 0), ([2, 3, 4], 1), ([2, 3, 4], 2), ([3, 64], 1)]:
        yield case("softmax", f"{label(shape)}_{dim}", {"dim": dim}, x=shape)
    for dtype in ("f16", "bf16"):
        yield case("softmax", f"3x17_-1_{dtype}", {"dim": -1}, x=([3, 17], dtype))


def activation_cases(op: str) -> Iterator[dict]:
    for approximate in ("none", "tanh") if op == "gelu" else (None,):
        attrs = {} if approximate is None else {"approximate": approximate}
        suffix = "" if approximate is None else f"_{approximate}"
        for shape in ([], [2, 16], [2, 3, 17]):
            yield case(op, label(shape) + suffix, attrs, x=shape)
        for dtype in ("f16", "bf16"):
            yield case(op, f"3x17_{dtype}{suffix}", attrs, x=([3, 17], dtype))


def rms_norm_cases() -> Iterator[dict]:
    for shape in ([1, 1], [2, 16], [2, 3, 17], [64]):
        for eps, dtype in itertools.product((1e-5, 1e-6), DTYPES):
            yield case("rms_norm", f"{label(shape)}_{eps}_{dtype}", {"eps": eps}, x=shape, weight=(shape[-1:], dtype))


def layer_norm_cases() -> Iterator[dict]:
    for shape in ([1, 1], [2, 16], [2, 3, 17], [64]):
        d = shape[-1:]
        yield case("layer_norm", label(shape), {"eps": 1e-5}, x=shape)
        yield case("layer_norm", f"{label(shape)}_weight", {"eps": 1e-5}, x=shape, weight=d)
        yield case("layer_norm", f"{label(shape)}_affine", {"eps": 1e-5}, x=shape, weight=d, bias=d)


def embedding_cases() -> Iterator[dict]:
    for ids, dtype in itertools.product(([], [3], [4, 0, 4, 2]), DTYPES):
        yield case("embedding", f"5x7_{len(ids)}_{dtype}", {"ids": ids}, weight=([5, 7], dtype))


def attention_cases() -> Iterator[dict]:
    op = "scaled_dot_product_attention"
    for lead, t, s, d in [([], 1, 1, 4), ([], 5, 5, 16), ([3], 4, 4, 17), ([2, 3], 6, 6, 8)]:
        for causal in (False, True):
            shapes = {"q": [*lead, t, d], "k": [*lead, s, d], "v": [*lead, s, d]}
            name = f"{label(shapes['q'])}{'_causal' if causal else ''}"
            yield case(op, name, {"is_causal": causal}, **shapes)
    yield case(op, "2x3x4_2x5x4", {"is_causal": False}, q=[2, 3, 4], k=[2, 5, 4], v=[2, 5, 4])


# Head dimension and theta of SmolLM2-135M and Qwen2.5-0.5B.
ROTARY = [{"head_dim": 64, "theta": 100000}, {"head_dim": 64, "theta": 1000000}]


def rope_cases() -> Iterator[dict]:
    for shape, position in [([1, 2], 0), ([1, 4], 1), ([3, 16], 7), ([9, 64], 2000)]:
        yield case("rope", f"{label(shape)}_at_{position}", {"theta": 10000, "position": position}, x=shape)


def rotary_cases() -> Iterator[dict]:
    for config in ROTARY:
        name = f"{config['head_dim']}_{config['theta']}"
        yield case("rotary_frequencies", name, config)
        for position in (0, 1, 2000, 8191):
            yield case("rotary_embedding", f"{name}_at_{position}", {**config, "position": position})


def widening_cases() -> Iterator[dict]:
    patterns = torch.from_numpy(np.arange(65536, dtype=np.uint16))
    for name in ("f16", "bf16"):
        inputs = {"x": patterns.view(DTYPES[name])}
        yield document_case("to_f32", f"every_{name}", {}, inputs, reference("to_f32", {}, inputs))


def narrowing_cases(name: str) -> Iterator[dict]:
    """The midpoint above every 61st finite pattern, its two neighbors, and special values."""
    largest = 0x7BFF if name == "f16" else 0x7F7F
    # Ends with the largest finite value, above which the midpoint decides overflow to infinity.
    patterns = np.append(np.arange(0, largest, 61, dtype=np.uint16), np.uint16(largest))
    low = torch.from_numpy(patterns).view(DTYPES[name]).double()
    # The step above the largest value has the size of the step below it.
    below = torch.from_numpy(patterns[-1:] - 1).view(DTYPES[name]).double()
    high = torch.cat([torch.from_numpy(patterns[:-1] + 1).view(DTYPES[name]).double(), 2 * low[-1:] - below])
    middle = ((low + high) / 2).float()
    infinity = torch.tensor(torch.inf)
    points = torch.cat([middle, torch.nextafter(middle, -infinity), torch.nextafter(middle, infinity)])
    info = torch.finfo(torch.float32)
    special = torch.tensor([0.0, info.smallest_normal, 2.0**-149, 1.0, info.max, torch.inf, torch.nan])
    x = torch.cat([points, -points, special, -special])
    yield document_case(f"to_{name}", "rounding", {}, {"x": x}, reference(f"to_{name}", {}, {"x": x}))


def operations() -> dict[str, Iterator[dict]]:
    """Cases of fixtures/ops/ by file name."""
    return {
        **{op: binary_cases(op) for op in ("add", "sub", "mul")},
        **{op: reduction_cases(op) for op in ("sum", "mean")},
        **{op: activation_cases(op) for op in ("silu", "gelu")},
        "matmul": matmul_cases(),
        "linear": linear_cases(),
        "softmax": softmax_cases(),
        "rms_norm": rms_norm_cases(),
        "layer_norm": layer_norm_cases(),
        "embedding": embedding_cases(),
        "scaled_dot_product_attention": attention_cases(),
        "rope": rope_cases(),
        "rotary_embedding": rotary_cases(),
        "to_f32": widening_cases(),
        "to_f16": narrowing_cases("f16"),
        "to_bf16": narrowing_cases("bf16"),
    }


SUITES = {"ops": operations}


def dump(cases: list[dict]) -> str:
    """The layout of the Lean emitter: one tensor per line, so that a review shows which one changed."""

    def tensors(items: list[dict]) -> str:
        return "[" + ",".join(f"\n        {json.dumps(item)}" for item in items) + ("\n      ]" if items else "]")

    body = ",\n".join(
        f'    {{\n      "op": {json.dumps(c["op"])},\n      "case": {json.dumps(c["case"])},\n'
        f'      "attrs": {json.dumps(c["attrs"])},\n      "inputs": {tensors(c["inputs"])},\n'
        f'      "outputs": {tensors(c["outputs"])}\n    }}'
        for c in cases
    )
    head = f'  "schema": "bloodtorch.trace.v1",\n  "producer": {json.dumps(PRODUCER)},\n'
    return f'{{\n{head}  "cases": [\n{body}\n  ]\n}}\n'


def write(suite: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.json"):
        old.unlink()
    for name, cases in SUITES[suite]().items():
        text = dump(list(cases))
        if problems := check_document(json.loads(text)):
            raise ValueError(f"{name}: {problems[0]}")
        (directory / f"{name}.json").write_text(text, encoding="utf-8")


def lean_problems(directory: Path, tolerances: Path) -> list[str]:
    """Outputs of the Lean traces that differ from PyTorch by more than T-OP."""
    limit = next(t["value"] for t in load(tolerances)["tolerances"] if t["id"] == "T-OP")
    problems = []
    files = sorted(directory.glob("*.json"))
    if not files:
        return [f"{directory}: no Lean traces"]
    for path in files:
        for c in load(path)["cases"]:
            got = reference(c["op"], c["attrs"], {t["name"]: from_trace(t) for t in c["inputs"]})
            for tensor in c["outputs"]:
                name, want = tensor["name"], from_trace(tensor)
                where = f"{path.name}: {c['op']}/{c['case']}/{name}"
                if got[name].shape != want.shape:
                    problems.append(f"{where}: shape {list(want.shape)}, PyTorch has {list(got[name].shape)}")
                elif not torch.allclose(got[name], want, rtol=0, atol=limit):
                    problems.append(f"{where}: differs from PyTorch by {(got[name] - want).abs().max():.3g}")
    return problems


def check(suite: str, fixtures: Path) -> list[str]:
    """Differences between the committed traces of a suite and newly generated ones."""
    with tempfile.TemporaryDirectory() as directory:
        new, old = Path(directory), fixtures / suite
        write(suite, new)
        names = {p.name for p in new.iterdir()}
        if names != {p.name for p in old.glob("*.json")}:
            return [f"{suite}: the set of files differs"]
        problems = []
        for name in sorted(names):
            a, b = load(old / name), load(new / name)
            if a["producer"] == b["producer"]:
                if (old / name).read_bytes() != (new / name).read_bytes():
                    problems.append(f"{suite}/{name}: regeneration on the recorded platform gives other bytes")
            else:
                # Another processor may round differently in the last bits.
                problems += [f"{suite}/{name}: {problem}" for problem in compare_traces.compare(a, b)]
        return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--check", action="store_true", help="compare with the committed files, and write nothing")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "fixtures")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    problems = lean_problems(args.fixtures / "lean", args.fixtures / "tolerances.json")
    if args.check:
        problems += check(args.suite, args.fixtures)
    elif not problems:
        write(args.suite, args.fixtures / args.suite)
        command = f"uv run --directory tools python generate.py {args.suite}"
        record(args.fixtures, args.suite, f"torch {PRODUCER['version']}", command)
    print("\n".join(problems) or f"{args.suite}: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    with torch.no_grad():
        sys.exit(main())
