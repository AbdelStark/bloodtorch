"""Generate checkpoint greedy references and hidden-state goldens (RFC-0012, RFC-0014)."""

import hashlib
import json
import platform
import sys
import urllib.request
from pathlib import Path

import torch
import transformers
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from fixtures import ROOT, check_document, load

CACHE = ROOT / ".cache" / "models"
SUITE = "suite.json"
PROTOCOL = "protocol.json"
MAX_NEW_TOKENS = 64
MIN_GAP = 0.01
CONTEXT_TOKENS = 512
HIDDEN_CASE = "system"
FIXTURE_LIMIT = 50 * 1024 * 1024
MODELS = (
    ("smollm2-135m-instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("qwen2.5-0.5b-instruct", "Qwen/Qwen2.5-0.5B-Instruct"),
)
CATEGORIES = ("english", "code", "chinese", "french", "arithmetic", "list", "system", "context")
PROMPTS = {
    "english": [{"role": "user", "content": "What is the capital of France?"}],
    "code": [{"role": "user", "content": "Write a Python function that returns the sum of two integers."}],
    "chinese": [{"role": "user", "content": "用一句话介绍长城。"}],
    "french": [{"role": "user", "content": "Quelle est la capitale de l'Italie ?"}],
    "arithmetic": [{"role": "user", "content": "What is 17 times 19?"}],
    "list": [{"role": "user", "content": "List three primary colors."}],
    "system": [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Name one ocean."},
    ],
}
SETTINGS = {
    "do_sample": False,
    "repetition_penalty": 1.0,
    "max_new_tokens": MAX_NEW_TOKENS,
    "attn_implementation": "eager",
    "dtype": "float32",
}
PRODUCER = {
    "name": "transformers",
    "version": transformers.__version__.split("+")[0],
    "platform": f"{sys.platform}-{platform.machine()}",
}


def pinned() -> dict[str, dict]:
    document = load(ROOT / "fixtures" / "models.json")
    return {model["repo"]: model for model in document["models"]}


def file_digest(model: dict, name: str) -> dict:
    for file in model["files"]:
        if file["path"] == name:
            return file
    raise FileNotFoundError(f"{model['repo']} does not pin {name}")


def digest_matches(path: Path, digest: dict) -> bool:
    if not path.is_file() or path.stat().st_size != digest["bytes"]:
        return False
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest() == digest["sha256"]


def download(repo: str, revision: str, name: str, dest: Path, digest: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if digest_matches(dest, digest):
        return
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    hasher = hashlib.sha256()
    size = 0
    partial = dest.with_suffix(dest.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=300) as response, partial.open("wb") as handle:
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            hasher.update(chunk)
            size += len(chunk)
    if size != digest["bytes"] or hasher.hexdigest() != digest["sha256"]:
        partial.unlink(missing_ok=True)
        raise ValueError(f"{repo} {name} does not match fixtures/models.json")
    partial.replace(dest)


def ensure_files() -> dict[str, Path]:
    models = pinned()
    directories = {}
    for directory, repo in MODELS:
        model = models[repo]
        path = CACHE / directory
        for file in model["files"]:
            download(repo, model["revision"], file["path"], path / file["path"], file)
        directories[directory] = path
    return directories


def encode_chat(tokenizer: AutoTokenizer, messages: list[dict]) -> tuple[str, list[int]]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text, tokenizer.encode(text, add_special_tokens=False)


def context_messages(tokenizer: AutoTokenizer) -> list[dict]:
    unit = "alpha "
    content = "Repeat the last word of these notes.\n"
    while len(encode_chat(tokenizer, [{"role": "user", "content": content}])[1]) < CONTEXT_TOKENS:
        content += unit
    while (
        len(encode_chat(tokenizer, [{"role": "user", "content": content}])[1]) > CONTEXT_TOKENS
        and content.endswith(unit)
    ):
        content = content[: -len(unit)]
    messages = [{"role": "user", "content": content}]
    length = len(encode_chat(tokenizer, messages)[1])
    if length != CONTEXT_TOKENS:
        raise ValueError(f"context prompt has {length} tokens, not {CONTEXT_TOKENS}")
    return messages


def prompt_messages(tokenizer: AutoTokenizer, category: str) -> list[dict]:
    if category == "context":
        return context_messages(tokenizer)
    return PROMPTS[category]


def eos_ids(model: torch.nn.Module) -> set[int]:
    value = model.generation_config.eos_token_id
    if value is None:
        value = model.config.eos_token_id
    if isinstance(value, int):
        return {value}
    return set(value)


def without_eos(ids: list[int], eos: set[int]) -> list[int]:
    if ids and ids[-1] in eos:
        return ids[:-1]
    return ids


def greedy(model: torch.nn.Module, input_ids: list[int]) -> tuple[list[int], float]:
    pad = model.generation_config.pad_token_id
    if pad is None:
        pad = next(iter(eos_ids(model)))
    output = model.generate(
        torch.tensor([input_ids]),
        do_sample=False,
        repetition_penalty=1.0,
        max_new_tokens=MAX_NEW_TOKENS,
        pad_token_id=pad,
        return_dict_in_generate=True,
        output_scores=True,
    )
    new_ids = output.sequences[0].tolist()[len(input_ids) :]
    if not output.scores:
        raise ValueError("generate returned no scores")
    gaps = []
    for score in output.scores:
        top2 = torch.topk(score[0], 2).values
        gaps.append(float(top2[0] - top2[1]))
    gap = min(gaps)
    return without_eos(new_ids, eos_ids(model)), gap


def probe_names(layers: int) -> tuple[str, ...]:
    names = ["embed"]
    for index in range(layers):
        names.extend(
            (
                f"layers.{index}.input_layernorm",
                f"layers.{index}.self_attn",
                f"layers.{index}.mlp",
                f"layers.{index}",
            )
        )
    names.extend(("norm", "logits"))
    return tuple(names)


def hidden_states(model: torch.nn.Module, input_ids: list[int]) -> dict[str, torch.Tensor]:
    found: dict[str, torch.Tensor] = {}

    def keep(name: str, module: torch.nn.Module) -> None:
        def hook(_module, _args, result):
            tensor = result[0] if isinstance(result, tuple) else result
            found[name] = tensor[0].detach().contiguous().cpu()

        module.register_forward_hook(hook)

    for index, layer in enumerate(model.model.layers):
        keep(f"layers.{index}", layer)
        for part in ("input_layernorm", "self_attn", "mlp"):
            keep(f"layers.{index}.{part}", getattr(layer, part))
    keep("embed", model.model.embed_tokens)
    keep("norm", model.model.norm)
    keep("logits", model.lm_head)
    with torch.no_grad():
        model(torch.tensor([input_ids]), use_cache=False)
    names = probe_names(len(model.model.layers))
    missing = [name for name in names if name not in found]
    if missing:
        raise RuntimeError(f"checkpoint missed probe points {missing}")
    return {name: found[name] for name in names}


def load_checkpoint(directory: Path) -> tuple[AutoTokenizer, torch.nn.Module]:
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.eval()
    return tokenizer, model


def model_document(directory: str, path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    tokenizer, model = load_checkpoint(path)
    prompts = []
    hidden_ids = None
    for category in CATEGORIES:
        text, input_ids = encode_chat(tokenizer, prompt_messages(tokenizer, category))
        output_ids, gap = greedy(model, input_ids)
        admitted = gap >= MIN_GAP
        prompts.append(
            {
                "case": category,
                "category": category,
                "text": text,
                "input_ids": input_ids,
                "output_ids": output_ids,
                "gap": gap,
                "admitted": admitted,
            }
        )
        if category == HIDDEN_CASE:
            hidden_ids = input_ids
    if hidden_ids is None:
        raise RuntimeError(f"{directory} is missing the hidden-state prompt {HIDDEN_CASE}")
    tensors = hidden_states(model, hidden_ids)
    document = {
        "model": directory,
        "hidden_case": HIDDEN_CASE,
        "tensors": f"{directory}.safetensors",
        "prompts": prompts,
    }
    return document, tensors


def document() -> tuple[dict, dict[str, dict[str, torch.Tensor]]]:
    directories = ensure_files()
    models = []
    tensors = {}
    for directory, _repo in MODELS:
        entry, hidden = model_document(directory, directories[directory])
        models.append(entry)
        tensors[directory] = hidden
    return {
        "schema": "bloodtorch.llm.v1",
        "producer": PRODUCER,
        "settings": SETTINGS,
        "min_gap": MIN_GAP,
        "models": models,
    }, tensors


def dump(document: dict) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def write(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.iterdir():
        if old.is_file() and old.name != PROTOCOL:
            old.unlink()
    suite, tensors = document()
    text = dump(suite)
    if problems := check_document(json.loads(text)):
        raise ValueError(problems[0])
    (directory / SUITE).write_text(text, encoding="utf-8")
    for name, values in tensors.items():
        save_file(values, directory / f"{name}.safetensors")


def problems_in(document: dict, directory: Path) -> list[str]:
    problems = []
    names = [entry["model"] for entry in document["models"]]
    expected = [directory_name for directory_name, _repo in MODELS]
    if names != expected:
        problems.append("llm: models are not both pinned checkpoints")
    for entry in document["models"]:
        categories = [prompt["category"] for prompt in entry["prompts"]]
        if categories != list(CATEGORIES):
            problems.append(f"llm/{entry['model']}: categories differ from the suite list")
        if entry["hidden_case"] != HIDDEN_CASE:
            problems.append(f"llm/{entry['model']}: hidden_case is not {HIDDEN_CASE}")
        tensor_path = directory / entry["tensors"]
        if not tensor_path.is_file():
            problems.append(f"llm/{entry['tensors']}: missing")
        for prompt in entry["prompts"]:
            where = f"llm/{entry['model']}/{prompt['case']}"
            if prompt["case"] != prompt["category"]:
                problems.append(f"{where}: case and category differ")
            if prompt["category"] == "context" and len(prompt["input_ids"]) != CONTEXT_TOKENS:
                problems.append(f"{where}: context length is {len(prompt['input_ids'])}, not {CONTEXT_TOKENS}")
            if prompt["admitted"] != (prompt["gap"] >= MIN_GAP):
                problems.append(f"{where}: admission does not match the gap")
            if prompt["admitted"] and prompt["gap"] < MIN_GAP:
                problems.append(f"{where}: admitted gap {prompt['gap']} is below {MIN_GAP}")
            if not prompt["output_ids"]:
                problems.append(f"{where}: no greedy ids")
    fixtures = directory.parent
    tree = sum(path.stat().st_size for path in fixtures.rglob("*") if path.is_file())
    if tree >= FIXTURE_LIMIT:
        problems.append(f"llm: fixtures are {tree} bytes, not below {FIXTURE_LIMIT}")
    return problems


def tensor_problems(want: dict[str, torch.Tensor], got: dict[str, torch.Tensor], where: str) -> list[str]:
    problems = []
    if set(want) != set(got):
        return [f"{where}: tensor names differ"]
    hidden = next(t["value"] for t in load(ROOT / "fixtures" / "tolerances.json")["tolerances"] if t["id"] == "T-HIDDEN")
    logit = next(t["value"] for t in load(ROOT / "fixtures" / "tolerances.json")["tolerances"] if t["id"] == "T-LOGIT")
    for name in want:
        left, right = want[name], got[name]
        if left.shape != right.shape:
            problems.append(f"{where}/{name}: shape {list(right.shape)}, expected {list(left.shape)}")
            continue
        scale = logit if name == "logits" else hidden
        limit = scale * float(left.abs().max())
        error = float((right - left).abs().max())
        if error > limit:
            problems.append(f"{where}/{name}: differs by {error:.3g}, limit {limit:.3g}")
    return problems


def same_ids(committed: dict, fresh: dict) -> list[str]:
    problems = []
    if committed["settings"] != fresh["settings"] or committed["min_gap"] != fresh["min_gap"]:
        problems.append("llm/suite.json: settings differ")
    for old, new in zip(committed["models"], fresh["models"], strict=True):
        if old["model"] != new["model"] or old["hidden_case"] != new["hidden_case"]:
            problems.append(f"llm/{old['model']}: model entry differs")
            continue
        for left, right in zip(old["prompts"], new["prompts"], strict=True):
            where = f"llm/{old['model']}/{left['case']}"
            if left["input_ids"] != right["input_ids"] or left["text"] != right["text"]:
                problems.append(f"{where}: prompt ids or text differ")
            if left["output_ids"] != right["output_ids"]:
                problems.append(f"{where}: greedy ids differ")
            if left["admitted"] and right["gap"] < MIN_GAP:
                problems.append(f"{where}: recomputed gap {right['gap']} is below {MIN_GAP}")
    return problems


def recompute_from_committed(committed: dict) -> tuple[dict, dict[str, dict[str, torch.Tensor]]]:
    directories = ensure_files()
    models = []
    tensors = {}
    for entry in committed["models"]:
        tokenizer, model = load_checkpoint(directories[entry["model"]])
        prompts = []
        hidden_ids = None
        for prompt in entry["prompts"]:
            text, input_ids = encode_chat(tokenizer, prompt_messages(tokenizer, prompt["category"]))
            output_ids, gap = greedy(model, prompt["input_ids"])
            prompts.append(
                {
                    "case": prompt["case"],
                    "category": prompt["category"],
                    "text": text,
                    "input_ids": input_ids,
                    "output_ids": output_ids,
                    "gap": gap,
                    "admitted": gap >= MIN_GAP,
                }
            )
            if prompt["case"] == entry["hidden_case"]:
                hidden_ids = prompt["input_ids"]
        if hidden_ids is None:
            raise RuntimeError(f"{entry['model']} is missing the hidden-state prompt")
        tensors[entry["model"]] = hidden_states(model, hidden_ids)
        models.append(
            {
                "model": entry["model"],
                "hidden_case": entry["hidden_case"],
                "tensors": entry["tensors"],
                "prompts": prompts,
            }
        )
    return {
        "schema": committed["schema"],
        "producer": PRODUCER,
        "settings": SETTINGS,
        "min_gap": MIN_GAP,
        "models": models,
    }, tensors


def protocol_problems(directory: Path, suite: dict) -> list[str]:
    path = directory / PROTOCOL
    if not path.is_file():
        return ["llm/protocol.json: missing"]
    document = load(path)
    if problems := check_document(document):
        return [f"llm/protocol.json: {problems[0]}"]
    smol = next((entry for entry in suite["models"] if entry["model"] == "smollm2-135m-instruct"), None)
    if smol is None:
        return ["llm/protocol.json: suite has no SmolLM2 prompts"]
    context = next((prompt["input_ids"] for prompt in smol["prompts"] if prompt["case"] == "context"), None)
    if context is None:
        return ["llm/protocol.json: suite has no context prompt"]
    problems = []
    for prompt in document["prefill"]:
        if len(prompt["input_ids"]) != prompt["length"]:
            problems.append(f"llm/protocol.json: prefill {prompt['length']} has {len(prompt['input_ids'])} ids")
        elif prompt["input_ids"] != context[: prompt["length"]]:
            problems.append(f"llm/protocol.json: prefill {prompt['length']} is not a prefix of the context prompt")
    if document["decode"]["input_ids"] != context[: document["decode"]["prompt_tokens"]]:
        problems.append("llm/protocol.json: decode prompt is not a prefix of the context prompt")
    return problems


def check(fixtures: Path) -> list[str]:
    directory = fixtures / "llm"
    path = directory / SUITE
    if not path.is_file():
        return ["llm: the set of files differs"]
    committed = load(path)
    problems = problems_in(committed, directory)
    expected = {SUITE, PROTOCOL, *(f"{name}.safetensors" for name, _repo in MODELS)}
    if {item.name for item in directory.iterdir() if item.is_file()} != expected:
        problems.append("llm: the set of files differs")
        return problems
    problems += protocol_problems(directory, committed)
    if committed["producer"] == PRODUCER:
        fresh, tensors = document()
        if path.read_bytes() != dump(fresh).encode("utf-8"):
            problems.append("llm/suite.json: regeneration on the recorded platform gives other bytes")
        for name, values in tensors.items():
            committed_tensors = load_file(directory / f"{name}.safetensors")
            if set(committed_tensors) != set(values) or any(
                not torch.equal(committed_tensors[key], values[key]) for key in values
            ):
                problems.append(f"llm/{name}.safetensors: regeneration on the recorded platform gives other tensors")
        return problems
    fresh, tensors = recompute_from_committed(committed)
    problems += same_ids(committed, fresh)
    for entry in committed["models"]:
        want = load_file(directory / entry["tensors"])
        problems += tensor_problems(want, tensors[entry["model"]], f"llm/{entry['model']}")
    return problems
