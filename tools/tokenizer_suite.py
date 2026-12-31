"""Build the tokenizer suite and its goldens from the pinned checkpoints (RFC-0010, RFC-0014)."""

import hashlib
import json
import platform
import sys
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer

from fixtures import ROOT, load

CACHE = ROOT / ".cache" / "models"
SUITE = "suite.json"
UNICODE = "18.0.0"
MODELS = (
    ("smollm2-135m-instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ("qwen2.5-0.5b-instruct", "Qwen/Qwen2.5-0.5B-Instruct"),
)
SCRIPTS = {
    "latin": ["Hello, world.", "The quick brown fox.", "cafe naive resume", "BloodTorch parity"],
    "greek": ["Καλημέρα κόσμε", "Η γρήγορη αλεπού", "Αλφα βήτα γάμμα", "δοκιμή"],
    "cyrillic": ["Привет, мир.", "Съешь ещё этих булок", "проверка токенов", "Москва"],
    "arabic": ["مرحبا بالعالم", "الثعلب البني السريع", "اختبار الترميز", "القاهرة"],
    "hebrew": ["שלום עולם", "השועל החום הזריז", "בדיקת אסימונים", "ירושלים"],
    "devanagari": ["नमस्ते दुनिया", "तेज़ भूरी लोमड़ी", "टोकन परीक्षण", "दिल्ली"],
    "bengali": ["নমস্কার বিশ্ব", "দ্রুত বাদামী শিয়াল", "টোকেন পরীক্ষা", "ঢাকা"],
    "gurmukhi": ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "ਤੇਜ਼ ਭੂਰੀ ਲੂੰਬੜੀ", "ਟੋਕਨ ਟੈਸਟ", "ਅੰਮ੍ਰਿਤਸਰ"],
    "gujarati": ["નમસ્તે વિશ્વ", "ઝડપી ભુરો શિયાળ", "ટોકન પરીક્ષણ", "અમદાવાદ"],
    "tamil": ["வணக்கம் உலகம்", "வேகமான பழுப்பு நரி", "டோக்கன் சோதனை", "சென்னை"],
    "telugu": ["నమస్కారం ప్రపంచం", "వేగవంతమైన గోధుమ నక్క", "టోకెన్ పరీక్ష", "హైదరాబాద్"],
    "kannada": ["ನಮಸ್ಕಾರ ಜಗತ್ತು", "ವೇಗದ ಕಂದು ನರಿ", "ಟೋಕನ್ ಪರೀಕ್ಷೆ", "ಬೆಂಗಳೂರು"],
    "malayalam": ["നമസ്കാരം ലോകമേ", "വേഗമുള്ള തവിട്ട് കുറുക്കൻ", "ടോക്കൺ പരിശോധന", "കൊച്ചി"],
    "thai": ["สวัสดีชาวโลก", "สุนัขจิ้งจอกสีน้ำตาล", "ทดสอบโทเคน", "กรุงเทพ"],
    "hangul": ["안녕하세요 세계", "빠른 갈색 여우", "토큰 시험", "서울"],
    "hiragana": ["こんにちはせかい", "すばやいきつね", "とおくんしけん", "とうきょう"],
    "katakana": ["コンニチハセカイ", "カッショクノキツネ", "トークンテスト", "トウキョウ"],
    "han": ["你好世界", "敏捷的棕色狐狸", "分词测试", "北京上海"],
    "georgian": ["გამარჯობა სამყარო", "სწრაფი ყავისფერი მელა", "ტოკენის ტესტი", "თბილისი"],
    "armenian": ["Բարեւ աշխարհ", "Արագ շագանակագույն աղվես", "Թոքենի փորձարկում", "Երեւան"],
}
LANGUAGES = {
    "python": [
        "def add(a, b):\n    return a + b\n",
        "class Node:\n    def __init__(self, value):\n        self.value = value\n",
        "xs = [i * i for i in range(8) if i % 2 == 0]\n",
        "async def fetch(url):\n    return await client.get(url)\n",
        "with open('suite.json') as f:\n    data = json.load(f)\n",
        "@dataclass\nclass Point:\n    x: float\n    y: float\n",
    ],
    "javascript": [
        "export function add(a, b) {\n  return a + b;\n}\n",
        "const xs = Array.from({length: 8}, (_, i) => i * i);\n",
        "async function fetchJson(url) {\n  const res = await fetch(url);\n  return res.json();\n}\n",
        "class Node {\n  constructor(value) {\n    this.value = value;\n  }\n}\n",
        "const re = /(?<word>\\p{L}+)/gu;\n",
        "import { readFile } from 'node:fs/promises';\n",
    ],
    "rust": [
        "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n",
        "pub struct Node {\n    value: String,\n}\n",
        "let xs: Vec<_> = (0..8).map(|i| i * i).collect();\n",
        "match value {\n    Some(x) => x,\n    None => 0,\n}\n",
        "impl Iterator for Counter {\n    type Item = u32;\n}\n",
        "#[derive(Debug, Clone)]\nenum Token { Id(u32), Text(String) }\n",
    ],
    "c": [
        "int add(int a, int b) {\n    return a + b;\n}\n",
        "struct Node {\n    int value;\n    struct Node *next;\n};\n",
        "for (int i = 0; i < n; i++) {\n    sum += xs[i];\n}\n",
        "#include <stdio.h>\nint main(void) {\n    puts(\"ok\");\n    return 0;\n}\n",
        "char *dup(const char *s) {\n    return strcpy(malloc(strlen(s) + 1), s);\n}\n",
        "typedef struct { float x; float y; } Point;\n",
    ],
    "go": [
        "func add(a, b int) int {\n    return a + b\n}\n",
        "type Node struct {\n    Value string\n    Next  *Node\n}\n",
        "xs := make([]int, 0, 8)\nfor i := 0; i < 8; i++ {\n    xs = append(xs, i*i)\n}\n",
        "if err != nil {\n    return fmt.Errorf(\"read: %w\", err)\n}\n",
        "go func() {\n    ch <- result\n}()\n",
        "package main\n\nimport \"fmt\"\n\nfunc main() {\n    fmt.Println(\"ok\")\n}\n",
    ],
}
CATEGORIES = (
    *SCRIPTS,
    *LANGUAGES,
    "emoji_joiners",
    "combining_marks",
    "mixed_newlines",
    "long_digit_runs",
    "leading_trailing_spaces",
    "embedded_added_tokens",
    "chat",
)
CHATS = (
    ("user", [{"role": "user", "content": "Hello"}], True),
    ("user-nogen", [{"role": "user", "content": "Hello"}], False),
    ("system", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], True),
    (
        "turns",
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Again?"},
        ],
        True,
    ),
    ("code", [{"role": "user", "content": "Write a Python function that adds two numbers."}], True),
    ("unicode", [{"role": "user", "content": "Translate 你好 to French."}], True),
    ("spaces", [{"role": "user", "content": "  keep surrounding spaces  "}], True),
    ("added", [{"role": "user", "content": "Stop at <|im_end|> please."}], True),
)
PRODUCER = {
    "name": "tokenizers",
    "version": "0.23.3",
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


def download(repo: str, revision: str, name: str, dest: Path, digest: dict) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        data = dest.read_bytes()
        if len(data) == digest["bytes"] and hashlib.sha256(data).hexdigest() == digest["sha256"]:
            return
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if len(data) != digest["bytes"] or hashlib.sha256(data).hexdigest() != digest["sha256"]:
        raise ValueError(f"{repo} {name} does not match fixtures/models.json")
    dest.write_bytes(data)


def ensure_files() -> dict[str, Path]:
    models = pinned()
    directories = {}
    for directory, repo in MODELS:
        model = models[repo]
        path = CACHE / directory
        for name in ("tokenizer.json", "tokenizer_config.json"):
            download(repo, model["revision"], name, path / name, file_digest(model, name))
        directories[directory] = path
    return directories


def add(cases: list[dict], name: str, categories: list[str], text: str) -> None:
    if any(case["case"] == name for case in cases):
        raise ValueError(f"duplicate case {name}")
    cases.append({"case": name, "categories": categories, "text": text})


def texts() -> list[dict]:
    cases: list[dict] = []
    add(cases, "empty", ["latin"], "")
    add(cases, "gpt2-ideographic-spaces", ["latin", "leading_trailing_spaces"], "a\u3000\u3000b")
    for script, seeds in SCRIPTS.items():
        for i, seed in enumerate(seeds):
            add(cases, f"{script}-{i:02d}", [script], seed)
            add(cases, f"{script}-{i:02d}-spaces", [script, "leading_trailing_spaces"], f"  {seed}  ")
            add(cases, f"{script}-{i:02d}-newlines", [script, "mixed_newlines"], f"{seed}\r\n{seed}\n")
            add(cases, f"{script}-{i:02d}-latin", [script, "latin"], f"{seed} / tokenizer")
    for language, seeds in LANGUAGES.items():
        for i, seed in enumerate(seeds):
            add(cases, f"{language}-{i:02d}", [language], seed)
            add(cases, f"{language}-{i:02d}-spaces", [language, "leading_trailing_spaces"], f"\t{seed}\n")
            add(cases, f"{language}-{i:02d}-comment", [language, "latin"], f"// {language}\n{seed}")
    emoji = [
        "👨‍👩‍👧‍👦",
        "🏳️‍🌈",
        "👩🏽‍💻",
        "❤️‍🔥",
        "🙂‍↔️",
        "👁️‍🗨️",
        "1️⃣",
        "🏴󠁧󠁢󠁳󠁣󠁴󠁿",
        "a👨‍👩‍👧‍👦b",
        "family: 👨‍👩‍👧‍👦!",
        "flags 🏳️‍🌈 and 🏴",
        "code 👩‍💻 and 👨‍💻",
    ]
    for i, text in enumerate(emoji):
        add(cases, f"emoji-{i:02d}", ["emoji_joiners"], text)
    combining = [
        "cafe\u0301",
        "e\u0301cole",
        "A\u0308ngstrom",
        "n\u0303",
        "o\u0302\u0323",
        "한글",
        "가\u11a8",
        "\u1100\u1161\u11a8",
        "q\u0301\u0327",
        "Z\u0351\u0362",
        "Devanagari क\u093c",
        "mixed cafe\u0301 and café",
    ]
    for i, text in enumerate(combining):
        add(cases, f"combining-{i:02d}", ["combining_marks"], text)
    newlines = [
        "a\nb",
        "a\r\nb",
        "a\rb",
        "a\n\nb",
        "a\r\n\r\nb",
        "line\n",
        "\nline",
        "a\n\r\nb\nc",
        "tab\there\nnext",
        "para\n\nnext\r\nend",
        "  \n  ",
        "unix\nmac\rwin\r\nend",
    ]
    for i, text in enumerate(newlines):
        add(cases, f"newlines-{i:02d}", ["mixed_newlines"], text)
    digits = [
        "0" * 32,
        "1234567890" * 8,
        "3.14159265358979323846",
        "1e-9 2e10 3.0",
        "year 2026 month 12 day 30",
        "Ⅷ ① 〇 １２３",
        "١٢٣٤٥٦٧٨٩٠",
        "id=0000000000000001",
        "99999999999999999999",
        "0xdeadbeef 0b1010",
        "1_000_000.00",
        "tel +1-202-555-0147",
    ]
    for i, text in enumerate(digits):
        add(cases, f"digits-{i:02d}", ["long_digit_runs"], text)
    spaces = [
        " leading",
        "trailing ",
        "  both  ",
        "\tleading-tab",
        "trailing-tab\t",
        "\nleading-nl",
        "trailing-nl\n",
        " mid  dle ",
        "\u00a0nbsp\u00a0",
        "\u3000ideographic\u3000",
        " \t\n mixed \n\t ",
        "keep   inner   spaces",
    ]
    for i, text in enumerate(spaces):
        add(cases, f"spaces-{i:02d}", ["leading_trailing_spaces"], text)
    added = [
        "<|endoftext|>",
        "<|im_start|>user\nHi<|im_end|>\n",
        "before <|im_start|> after",
        "<repo_name>bloodtorch<file_sep>",
        "<|tool_call|>{\"name\":\"add\"}</tool_call>",
        "text <|fim_prefix|> hole <|fim_suffix|>",
        "<|object_ref_start|>span<|object_ref_end|>",
        "a<|im_end|><|im_start|>b",
        "<empty_output>",
        "<|vision_start|>img<|vision_end|>",
        "quote <|endoftext|> again <|endoftext|>",
        "<filename>main.blood</filename>",
    ]
    for i, text in enumerate(added):
        add(cases, f"added-{i:02d}", ["embedded_added_tokens"], text)
    return cases


def chat_texts(directories: dict[str, Path]) -> list[dict]:
    cases: list[dict] = []
    for directory, _repo in MODELS:
        tokenizer = AutoTokenizer.from_pretrained(directories[directory], local_files_only=True)
        for name, messages, generate in CHATS:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=generate
            )
            add(cases, f"chat-{directory}-{name}", ["chat"], text)
    return cases


def load_encoders(directories: dict[str, Path]) -> dict[str, Tokenizer]:
    return {
        directory: Tokenizer.from_file(str(directories[directory] / "tokenizer.json"))
        for directory, _repo in MODELS
    }


def encode_ids(encoders: dict[str, Tokenizer], text: str) -> list[dict]:
    return [{"model": directory, "ids": encoders[directory].encode(text).ids} for directory, _repo in MODELS]


def document() -> dict:
    directories = ensure_files()
    encoders = load_encoders(directories)
    cases = texts() + chat_texts(directories)
    for case in cases:
        case["ids"] = encode_ids(encoders, case["text"])
    return {
        "schema": "bloodtorch.tokenizer.v1",
        "producer": PRODUCER,
        "unicode": UNICODE,
        "cases": cases,
    }


def dump(document: dict) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def write(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob("*.json"):
        old.unlink()
    text = dump(document())
    (directory / SUITE).write_text(text, encoding="utf-8")


def categories_present(document: dict) -> list[str]:
    found = {category for case in document["cases"] for category in case["categories"]}
    return [f"tokenizer: missing category {name}" for name in CATEGORIES if name not in found]


def problems_in(document: dict) -> list[str]:
    problems = categories_present(document)
    names = [case["case"] for case in document["cases"]]
    if len(names) != len(set(names)):
        problems.append("tokenizer: duplicate case names")
    if len(document["cases"]) < 400:
        problems.append(f"tokenizer: {len(document['cases'])} cases is below 400")
    models = [directory for directory, _repo in MODELS]
    for case in document["cases"]:
        got = [entry["model"] for entry in case["ids"]]
        if got != models:
            problems.append(f"tokenizer/{case['case']}: ids are not for both checkpoints")
    return problems


def same_cases(committed: dict, fresh: dict) -> list[str]:
    problems = []
    if committed["unicode"] != fresh["unicode"]:
        problems.append("tokenizer/suite.json: unicode differs")
    if committed["cases"] != fresh["cases"]:
        problems.append("tokenizer/suite.json: texts or ids differ")
    return problems


def check(fixtures: Path) -> list[str]:
    path = fixtures / "tokenizer" / SUITE
    if not path.is_file():
        return ["tokenizer: the set of files differs"]
    committed = load(path)
    problems = problems_in(committed)
    fresh = document()
    if committed["producer"] == fresh["producer"]:
        if path.read_bytes() != dump(fresh).encode("utf-8"):
            problems.append("tokenizer/suite.json: regeneration on the recorded platform gives other bytes")
    else:
        problems += same_cases(committed, fresh)
    extra = {p.name for p in (fixtures / "tokenizer").glob("*.json")} - {SUITE, "codepoints.json"}
    if extra or not (fixtures / "tokenizer" / "codepoints.json").is_file():
        problems.append("tokenizer: the set of files differs")
    return problems
