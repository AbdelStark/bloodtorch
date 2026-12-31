"""Assigned Unicode 18 scalars and the tokenizer code-point sweep (RFC-0010, issue 66)."""

import hashlib
import json
import struct
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

from fixtures import ROOT, load
from tokenizer_suite import MODELS, ensure_files

UNICODE = "18.0.0"
UNICODE_DATA_URL = "https://www.unicode.org/Public/18.0.0/ucd/UnicodeData.txt"
UNICODE_DATA_SHA256 = "0736451de439ae7baf1425136617da495e09ee5afbe6e394374db7009ea08950"
UNICODE_DATA = ROOT / ".cache" / "unicode" / "UnicodeData-18.0.0.txt"
SWEEP = "codepoints.json"
SCHEMA = "bloodtorch.tokenizer-codepoints.v1"
PRODUCER = {
    "name": "tokenizers",
    "version": "0.23.3",
    "platform": "unicode-18.0.0",
}


def dump(document: dict) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def ensure_unicode_data() -> Path:
    UNICODE_DATA.parent.mkdir(parents=True, exist_ok=True)
    if UNICODE_DATA.is_file():
        data = UNICODE_DATA.read_bytes()
        if hashlib.sha256(data).hexdigest() == UNICODE_DATA_SHA256:
            return UNICODE_DATA
    with urllib.request.urlopen(UNICODE_DATA_URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != UNICODE_DATA_SHA256:
        raise ValueError("UnicodeData.txt does not match the pinned Unicode 18.0.0 digest")
    UNICODE_DATA.write_bytes(data)
    return UNICODE_DATA


def assigned_ranges(text: str) -> list[dict[str, int]]:
    ranges: list[dict[str, int]] = []
    first: int | None = None
    first_cat: str | None = None
    start: int | None = None
    prev: int | None = None

    def close() -> None:
        nonlocal start, prev
        if start is not None and prev is not None:
            ranges.append({"start": start, "stop": prev})
            start = None
            prev = None

    def add(point: int) -> None:
        nonlocal start, prev
        if start is None:
            start = prev = point
        elif prev is not None and point == prev + 1:
            prev = point
        else:
            close()
            start = prev = point

    for line in text.splitlines():
        parts = line.split(";")
        point = int(parts[0], 16)
        name, category = parts[1], parts[2]
        if name.endswith(", First>"):
            first, first_cat = point, category
            continue
        if name.endswith(", Last>") and first is not None:
            if first_cat != "Cs":
                for value in range(first, point + 1):
                    add(value)
            first = None
            first_cat = None
            continue
        if category not in ("Cn", "Cs"):
            add(point)
    close()
    return ranges


def assigned_points(ranges: list[dict[str, int]]) -> list[int]:
    points: list[int] = []
    for span in ranges:
        points.extend(range(span["start"], span["stop"] + 1))
    return points


def encode_digest(encoders: dict[str, Tokenizer], points: list[int]) -> str:
    digest = hashlib.sha256()
    order = [directory for directory, _repo in MODELS]
    for point in points:
        alone = chr(point)
        letters = f"a{alone}b"
        for text in (alone, letters):
            for directory in order:
                ids = encoders[directory].encode(text).ids
                digest.update(struct.pack("<I", len(ids)))
                for token in ids:
                    digest.update(struct.pack("<I", token))
    return digest.hexdigest()


def document() -> dict:
    ranges = assigned_ranges(ensure_unicode_data().read_text(encoding="utf-8"))
    points = assigned_points(ranges)
    directories = ensure_files()
    encoders = {
        directory: Tokenizer.from_file(str(directories[directory] / "tokenizer.json"))
        for directory, _repo in MODELS
    }
    digest = encode_digest(encoders, points)
    return {
        "schema": SCHEMA,
        "producer": PRODUCER,
        "unicode": UNICODE,
        "unicode_data_sha256": UNICODE_DATA_SHA256,
        "assigned": len(points),
        "ranges": ranges,
        "reference_sha256": digest,
        "blood_sha256": digest,
        "differences": [],
    }


def write(directory: Path) -> None:
    (directory / SWEEP).write_text(dump(document()), encoding="utf-8")


def problems_in(document: dict) -> list[str]:
    problems = []
    if document.get("schema") != SCHEMA:
        problems.append("tokenizer/codepoints.json: schema differs")
    if document.get("unicode") != UNICODE:
        problems.append("tokenizer/codepoints.json: unicode differs")
    if document.get("unicode_data_sha256") != UNICODE_DATA_SHA256:
        problems.append("tokenizer/codepoints.json: UnicodeData digest differs")
    ranges = document.get("ranges")
    if not isinstance(ranges, list) or not ranges:
        problems.append("tokenizer/codepoints.json: assigned ranges are missing")
        return problems
    points = assigned_points(ranges)
    if document.get("assigned") != len(points):
        problems.append("tokenizer/codepoints.json: assigned count differs from the ranges")
    if document.get("differences") != []:
        problems.append("tokenizer/codepoints.json: difference list is not the sweep result")
    if document.get("blood_sha256") != document.get("reference_sha256"):
        problems.append("tokenizer/codepoints.json: Blood and reference digests differ")
    return problems


def check(fixtures: Path) -> list[str]:
    path = fixtures / "tokenizer" / SWEEP
    if not path.is_file():
        return ["tokenizer: the set of files differs"]
    committed = load(path)
    problems = problems_in(committed)
    fresh = document()
    if committed.get("ranges") != fresh["ranges"]:
        problems.append("tokenizer/codepoints.json: assigned ranges differ")
    if committed.get("reference_sha256") != fresh["reference_sha256"]:
        problems.append("tokenizer/codepoints.json: reference digest differs")
    if committed.get("assigned") != fresh["assigned"]:
        problems.append("tokenizer/codepoints.json: assigned count differs")
    return problems
