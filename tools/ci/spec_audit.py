"""Check that no theorem of the Lean specification rests on an unproved claim (RFC-0013, Audit).

Run after `lake build`. With --update, rewrite spec/axioms.txt from the current proofs.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SPEC = ROOT / "spec"
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def print_axioms(file: Path) -> str:
    run = subprocess.run(["lake", "env", "lean", str(file)], cwd=SPEC, capture_output=True, text=True)
    if run.returncode:
        raise SystemExit(f"{file} does not compile:\n{run.stdout}{run.stderr}")
    return run.stdout


def axiom_problems(output: str) -> list[str]:
    """Theorems in the output of `#print axioms` that use an axiom outside ALLOWED."""
    # Lean wraps long lists, so join each statement before reading it.
    statements = re.findall(r"^'([^']+)' depends on axioms:\s*\[([^\]]*)\]", output, re.MULTILINE)
    return [
        f"{theorem} depends on {axiom}"
        for theorem, axioms in statements
        for axiom in re.split(r",\s*", axioms)
        if axiom not in ALLOWED
    ]


def source_problems(sources: dict[str, str]) -> list[str]:
    return [
        f"{name}:{number}: forbidden word {word}"
        for name, text in sources.items()
        for number, line in enumerate(text.splitlines(), 1)
        for word in re.findall(r"\b(?:sorry|admit|axiom|native_decide)\b", line)
    ]


def coverage_problems(theorems: str, audit: str) -> list[str]:
    declared = re.findall(r"^\s*(?:private |protected )?(?:theorem|lemma) (\S+)", theorems, re.MULTILINE)
    printed = set(re.findall(r"^#print axioms (\S+)", audit, re.MULTILINE))
    return [f"Audit.lean does not print {name}" for name in declared if name not in printed]


def main() -> int:
    audit = SPEC / "BloodTorchSpec/Audit.lean"
    output = print_axioms(audit)
    expected = SPEC / "axioms.txt"
    if sys.argv[1:] == ["--update"]:
        expected.write_text(output, encoding="utf-8")
    sources = {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in sorted(SPEC.glob("**/*.lean"))}
    found = axiom_problems(output) + source_problems(sources)
    found += coverage_problems((SPEC / "BloodTorchSpec/Theorems.lean").read_text(), audit.read_text())
    if output != expected.read_text(encoding="utf-8"):
        found.append("the audit output differs from spec/axioms.txt; run tools/ci/spec_audit.py --update and review")
    print("\n".join(found) or f"spec audit: {len(output.splitlines())} theorems, no unproved claim")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
