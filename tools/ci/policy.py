"""Check the repository rules that neither the compiler nor the tests enforce.

Rules: RFC-0002 (core manifest, unsafe code, visibility), docs/spec/01-architecture.md (allowed module use),
TEN-4, ERR-4, API-5, SEC-11 (pinned actions), relative Markdown links, error codes, TST-1, and TST-2.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PACKAGES = ("lib", "host", "wasm", "cli", "bench")

# "May use" column of docs/spec/01-architecture.md. `tensor` stands for names directly under `bt`.
ALLOWED_USE = {
    "tensor": set(),
    "ops": set(),
    "autograd": {"tensor", "ops"},
    "nn": {"tensor", "ops", "autograd"},
    "hub": {"tensor", "nn"},
    "models": {"tensor", "ops", "autograd", "nn", "hub"},
}
# Upward references that the same document declares, and the only part of `nn` that `hub` may use.
DECLARED = {"tensor": {"bt.autograd.NodeId", "bt.autograd.TapeOp", "bt.autograd.Tape", "bt.hub.LoadError"}}
RESTRICTED = {("hub", "nn"): {"bt.nn.Module", "bt.nn.ParamSpec", "bt.nn.ParamError"}}

ATTRIBUTES = r"^(?:@\w+(?:\([^)]*\))?\s+)*"
DECLARATION = r"(?:linear\s+|shareable\s+|extern\s+)*(?:fn|struct|enum|trait|service|layer|const|type)\s+([\w.]+)"
PUBLIC_ITEM = re.compile(ATTRIBUTES + r"pub\s+" + DECLARATION)
BARE_ITEM = re.compile(ATTRIBUTES + DECLARATION)


def code_only(text: str) -> str:
    """Blank out comments and string contents, keeping every line and column."""
    blank = lambda m: re.sub(r"[^\n]", " ", m[0])
    return re.sub(r'r#".*?"#|"(?:\\.|[^"\\\n])*"|//[^\n]*', blank, text, flags=re.DOTALL)


def check_core_manifest(files: dict[str, str]):
    path = "lib/package.blood"
    text = re.sub(r"//[^\n]*", "", files.get(path, ""))
    own = re.sub(r"\bDep\s*\{[^}]*\}", "", text)
    if not re.search(r"\bcaps:\s*\[\s*\]", own):
        yield f"{path}: caps must be []"
    if re.search(r"\bffi\b|\ballow_ffi\b", text):
        yield f"{path}: ffi is forbidden"
    deps = re.findall(r'\bDep\s*\{\s*name:\s*"([^"]*)"', text)
    if deps != ["regex"]:
        yield f'{path}: deps must be ["regex"], found {deps}'


def check_unsafe(files: dict[str, str]):
    for path, line, code in blood_lines(files, PACKAGES):
        if re.search(r"\bstd\s*\.\s*Unsafe\b", code):
            yield f"{path}:{line}: std.Unsafe is forbidden"


def check_host_access(files: dict[str, str]):
    for path, line, code in blood_lines(files, ("lib",)):
        if is_test(path):
            continue
        if found := re.search(r"\bstd\.(?:os|sys)\.\w+|\bdbg\s*\(", code):
            yield f"{path}:{line}: ERR-4: the core must not use {found[0].rstrip('( ')}"


def check_module_use(files: dict[str, str]):
    for path, line, code in blood_lines(files, ("lib",)):
        module = path.split("/")[1]
        if module not in ALLOWED_USE or is_test(path) or re.match(r"\s*namespace\s", code):
            continue
        for name in re.findall(r"\bbt\.\w+(?:\.\w+)*", code):
            segment = name.split(".")[1]
            target = segment if segment in ALLOWED_USE else "tensor"
            names = {".".join(name.split(".")[:3])}
            if target == module or names <= DECLARED.get(module, set()):
                continue
            allowed = RESTRICTED.get((module, target))
            if target not in ALLOWED_USE[module] or (allowed and not names <= allowed):
                yield f"{path}:{line}: {module} may not use {name}"


def check_visibility(files: dict[str, str]):
    for path, line, code in blood_lines(files, PACKAGES):
        if not is_test(path) and (item := BARE_ITEM.match(code)):
            yield f"{path}:{line}: item {item[1]} is neither pub nor priv"


def check_read_only_views(files: dict[str, str]):
    for path, text in files.items():
        if in_packages(path, PACKAGES):
            code = code_only(text)
            for item in re.finditer(r"\bpub\s+fn\s+([\w.]+)[^{]*?\bmut\s+\w+\s*:\s*(?:bt\.)?TensorView\b", code):
                line = code.count("\n", 0, item.start()) + 1
                yield f"{path}:{line}: TEN-4: {item[1]} takes a mutable view"


def check_doc_comments(files: dict[str, str]):
    for path, text in files.items():
        if not in_packages(path, ("lib",)) or is_test(path):
            continue
        documented = False
        for number, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("///"):
                documented = True
            elif item := PUBLIC_ITEM.match(stripped):
                if not documented:
                    yield f"{path}:{number}: API-5: public item {item[1]} has no documentation comment"
                documented = False
            elif not stripped.startswith("@"):
                documented = False


def check_actions(files: dict[str, str]):
    for path, text in files.items():
        if not re.fullmatch(r"\.github/(workflows|actions)/.*\.ya?ml", path):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if used := re.match(r"\s*(?:-\s*)?uses:\s*['\"]?([^\s'\"#]+)", line):
                if not re.fullmatch(r"\./.*|[^@]+@[0-9a-f]{40}|docker://[^@]+@sha256:[0-9a-f]{64}", used[1]):
                    yield f"{path}:{number}: action {used[1]} is not pinned by commit digest"


def anchors(markdown: str) -> set[str]:
    """Heading anchors as GitHub derives them."""
    found: dict[str, int] = {}
    result = set(re.findall(r"<a (?:id|name)=\"([^\"]+)\"", markdown))
    for heading in re.findall(r"^#{1,6}\s+(.*?)\s*#*$", without_fences(markdown), re.MULTILINE):
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
        slug = re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")
        count = found.get(slug, 0)
        found[slug] = count + 1
        result.add(f"{slug}-{count}" if count else slug)
    return result


def without_fences(markdown: str) -> str:
    return re.sub(r"^(\s*)(```+|~~~+).*?^\s*\2", "", markdown, flags=re.DOTALL | re.MULTILINE)


ERROR_GROUPS = "tensor|autograd|param|cache|load|tokenize|model|generate"
ERROR_CODE = re.compile(rf'"((?:{ERROR_GROUPS})\.[a-z][a-z0-9_]*)"')
DOC_CODE = re.compile(rf"^## ((?:{ERROR_GROUPS})\.[a-z][a-z0-9_]*)\s*$", re.MULTILINE)


def library_codes(files: dict[str, str]) -> set[str]:
    found: set[str] = set()
    for path, text in files.items():
        if in_packages(path, ("lib",)) and not is_test(path):
            found.update(ERROR_CODE.findall(re.sub(r"//[^\n]*", "", text)))
    return found


def check_error_codes(files: dict[str, str]):
    docs = files.get("docs/error-codes.md")
    implemented = library_codes(files)
    if docs is None and not implemented:
        return
    if docs is None:
        yield "docs/error-codes.md: missing"
        return
    documented = set(DOC_CODE.findall(docs))
    tests = "\n".join(text for path, text in files.items() if in_packages(path, ("lib",)) and is_test(path))
    for code in sorted(implemented - documented):
        yield f"docs/error-codes.md: missing {code}"
    for code in sorted(documented - implemented):
        yield f"docs/error-codes.md: {code} is not implemented"
    for code in sorted(implemented):
        if f'"{code}"' not in tests:
            yield f"lib tests: missing {code}"


# Variants that no code raises, so no test can trigger them.
UNRAISED = {
    # RFC-0003 declares it. Every operation promotes or converts instead of refusing a dtype.
    "TensorError.DTypeMismatch",
}
ERROR_ENUM = re.compile(r"\bpub enum (\w*Error)\s*\{(.*?)^\}", re.DOTALL | re.MULTILINE)
FAIL = re.compile(r"(.*?)\bfail\b(.*)")
# Lines that name a variant without expecting it: alternatives, codes, a fake that fails, and arms that reject.
NOT_EXPECTED = re.compile(r"(?<!\|)\|(?!\|)|\.code\(\)|\bfail\b|=> false|= false")


def check_error_variants(files: dict[str, str]):
    """TST-1. It reads names only, so it does not see which of two equally named variants a test expects."""
    code = {path: code_only(text) for path, text in files.items() if in_packages(path, PACKAGES)}
    expected, raised = [], []
    for path, text in code.items():
        if not is_test(path):
            raised += [m for m in map(FAIL.match, text.splitlines()) if m]
        elif path != "lib/error_codes_tests.blood":
            expected += [line for line in text.splitlines() if not NOT_EXPECTED.search(line)]
    for path, text in code.items():
        if not path.startswith("lib/") or is_test(path):
            continue
        for error, body in ERROR_ENUM.findall(text):
            for variant in re.findall(r"\b[A-Z]\w*", re.sub(r"\{[^}]*\}", "", body)):
                named = re.compile(rf"\.{variant}\b")
                if f"{error}.{variant}" in UNRAISED:
                    # An arm that catches the variant and passes it on does not raise it.
                    if any(named.search(m[2]) and not named.search(m[1]) for m in raised):
                        yield f"{path}: TST-1: {error}.{variant} is raised now, so remove it from UNRAISED and test it"
                elif not any(map(named.search, expected)):
                    yield f"{path}: TST-1: no test triggers {error}.{variant}"


INDEX = "docs/spec/03-data-model.md"
INVARIANT = r"[A-Z]+-\d+"


def named_tests(files: dict[str, str]) -> set[str]:
    """Identifiers at the start of the name of a Blood test, a program that must not compile, or a Python test."""
    found: set[str] = set()
    for path, text in files.items():
        if in_packages(path, PACKAGES) and is_test(path):
            for names in re.findall(rf'^test "({INVARIANT}(?:,? (?:and )?{INVARIANT})*)[ :]', text, re.MULTILINE):
                found.update(re.findall(INVARIANT, names))
        elif re.fullmatch(r"tools/ci/negative/\w+/refused\.blood", path):
            found.update(re.findall(rf"\A// ({INVARIANT}): ", text))
        elif path.startswith("tools/tests/"):
            found.update(re.findall(rf'"({INVARIANT})[ :]', text))
            found.update(f"{group.upper()}-{number}" for group, number in re.findall(r"def test_([a-z]+)(\d+)_", text))
    return found


def check_invariants(files: dict[str, str]):
    """TST-2."""
    index = files.get(INDEX, "").partition("## Invariant index")[2].partition("\n## ")[0]
    named = named_tests(files)
    for group, first, last in re.findall(r"^\| ([A-Z]+)-(\d+)(?: to [A-Z]+-(\d+))? \|", index, re.MULTILINE):
        for number in range(int(first), int(last or first) + 1):
            if f"{group}-{number}" not in named:
                yield f"{INDEX}: TST-2: no test is named after {group}-{number}"


def check_links(files: dict[str, str]):
    folders = {parent.as_posix() for path in files for parent in Path(path).parents}
    for path, text in files.items():
        if not path.endswith(".md"):
            continue
        for link in re.findall(r"\]\(<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\)", re.sub(r"`[^`\n]*`", "", without_fences(text))):
            if re.match(r"[a-z][a-z0-9+.-]*:", link):
                continue
            name, _, anchor = link.partition("#")
            target = normalize(path, name) if name else path
            if target not in files and target not in folders:
                yield f"{path}: broken link {link}"
            elif anchor and target.endswith(".md") and anchor not in anchors(files[target]):
                yield f"{path}: no heading for {link}"


def normalize(source: str, link: str) -> str:
    parts: list[str] = []
    for part in [*Path(source).parent.parts, *link.split("/")]:
        if part == "..":
            if not parts:
                return link
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return "/".join(parts) or "."


def in_packages(path: str, packages: tuple[str, ...]) -> bool:
    return path.endswith(".blood") and path.split("/")[0] in packages


def is_test(path: str) -> bool:
    return path.endswith(("_tests.blood", "_spec.blood", "/tests.blood"))


def blood_lines(files: dict[str, str], packages: tuple[str, ...]):
    for path, text in files.items():
        if in_packages(path, packages):
            for number, line in enumerate(code_only(text).splitlines(), 1):
                yield path, number, line


CHECKS = (
    check_core_manifest,
    check_unsafe,
    check_host_access,
    check_module_use,
    check_visibility,
    check_read_only_views,
    check_doc_comments,
    check_actions,
    check_links,
    check_error_codes,
    check_error_variants,
    check_invariants,
)


def read_tree(root: Path) -> dict[str, str]:
    """Text of every file that is tracked, or new and not ignored."""
    command = ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    names = subprocess.run(command, check=True, capture_output=True, text=True).stdout.split("\0")
    paths = [name for name in names if name and (root / name).is_file()]
    return {name: (root / name).read_text(encoding="utf-8", errors="replace") for name in sorted(paths)}


def problems(files: dict[str, str]) -> list[str]:
    return [problem for check in CHECKS for problem in check(files)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    found = problems(read_tree(parser.parse_args().root))
    print("\n".join(found) or "policy: ok")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
