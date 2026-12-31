import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ci"))
import negative


class Runner(unittest.TestCase):
    def problem(self, *commands: list[str]) -> str | None:
        return negative.problem(negative.Case("case", lambda root: None, list(commands), "expected text"))

    def test_a_gate_that_fails_for_the_expected_reason_is_accepted(self):
        self.assertIsNone(self.problem(["true"], ["sh", "-c", "echo expected text; exit 1"]))

    def test_a_gate_that_passes_is_reported(self):
        self.assertEqual(self.problem(["echo", "expected text"]), "the gate passed")

    def test_a_gate_that_fails_for_another_reason_is_reported(self):
        self.assertIn("without 'expected text'", self.problem(["false"]))
        self.assertIn("before the gate could judge", self.problem(["false"], ["sh", "-c", "echo expected text; exit 1"]))


if __name__ == "__main__":
    unittest.main()
