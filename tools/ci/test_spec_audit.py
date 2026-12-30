"""Tests of the audit. They need Lean, so the spec gate runs them, not the policy gate."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_audit

FIXTURE = Path(__file__).resolve().parent / "negative/HiddenSorry.lean"


class Audit(unittest.TestCase):
    def test_sorry_in_a_lemma_is_found(self):
        output = spec_audit.print_axioms(FIXTURE)
        self.assertEqual(spec_audit.axiom_problems(output), ["looks_proved depends on sorryAx"])

    def test_wrapped_axiom_list_is_read(self):
        output = "'a' depends on axioms: [propext,\n Classical.choice,\n mine]\n'b' does not depend on any axioms\n"
        self.assertEqual(spec_audit.axiom_problems(output), ["a depends on mine"])

    def test_forbidden_words(self):
        for word in ("sorry", "admit", "axiom", "native_decide"):
            with self.subTest(word):
                self.assertEqual(
                    spec_audit.source_problems({"a.lean": f"x\n  {word}\n"}), [f"a.lean:2: forbidden word {word}"]
                )
        self.assertEqual(spec_audit.source_problems({"a.lean": "#print axioms admits"}), [])

    def test_theorem_missing_from_the_audit(self):
        self.assertEqual(
            spec_audit.coverage_problems("theorem a : p\ntheorem b.c : q\n", "#print axioms a\n"),
            ["Audit.lean does not print b.c"],
        )


if __name__ == "__main__":
    unittest.main()
