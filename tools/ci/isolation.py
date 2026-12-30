"""Reject a change that edits both a kernel and the reference that judges it (RFC-0017, ISO-1 to ISO-3).

CI runs the copy of this file from the base branch, so it must not import anything from the project.
"""

import json
import re
import subprocess
import sys

PENDING = "fixtures/pending.json"
TOLERANCES = "fixtures/tolerances.json"
WORKSPACE = "workspace.blood"


def is_reference(path: str) -> bool:
    return path.startswith(("spec/", "fixtures/", "lib/ops/reference/"))


def is_kernel(path: str) -> bool:
    return path.startswith(("lib/ops/", "lib/tensor/")) and not is_reference(path)


def is_documentation(path: str) -> bool:
    return path.startswith("docs/") or path.endswith(".md")


def violations(paths: set[str], pending_only_shrinks: bool, pin_changed: bool) -> list[str]:
    """One line for each path that breaks a rule. `paths` holds both names of a renamed file."""
    found = []
    kernels = sorted(filter(is_kernel, paths))
    references = sorted(filter(is_reference, paths))
    judged = [p for p in references if not (p == PENDING and pending_only_shrinks)]
    if kernels and judged:
        found += [f"ISO-1: {p}: kernel changed together with a reference" for p in kernels]
        found += [f"ISO-1: {p}: reference changed together with a kernel" for p in judged]
    if TOLERANCES in paths:
        others = sorted(p for p in paths if p != TOLERANCES and not is_documentation(p))
        found += [f"ISO-2: {p}: changed together with {TOLERANCES}" for p in others]
    if pin_changed:
        found += [f"ISO-3: {p}: reference changed together with the toolchain pin" for p in references]
    return found


def pending_cases(text: str | None) -> set[str]:
    return set() if text is None else {json.dumps(c, sort_keys=True) for c in json.loads(text)["cases"]}


def toolchain(text: str | None) -> str | None:
    match = re.search(r'^\s*toolchain:\s*"([^"]*)"', text or "", re.MULTILINE)
    return match and match[1]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def read(commit: str, path: str) -> str | None:
    """Content of a file at a commit, or None when it does not exist there."""
    return git("show", f"{commit}:{path}") if git("ls-tree", commit, "--", path) else None


def main(base: str, head: str) -> int:
    fork = git("merge-base", base, head).strip()
    # Without rename detection a rename appears as a deletion and an addition, so both names count.
    paths = set(filter(None, git("diff", "--no-renames", "--name-only", "-z", fork, head).split("\0")))
    found = violations(
        paths,
        pending_only_shrinks=pending_cases(read(head, PENDING)) <= pending_cases(read(fork, PENDING)),
        pin_changed=toolchain(read(head, WORKSPACE)) != toolchain(read(fork, WORKSPACE)),
    )
    print("\n".join(found) or f"isolation: {len(paths)} changed paths, no violation")
    return 1 if found else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: isolation.py <base> <head>")
    sys.exit(main(sys.argv[1], sys.argv[2]))
