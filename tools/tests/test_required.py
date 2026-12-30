import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ci"))
from required import ACTIVE, NOT_YET_ACTIVE, failures


def needs(**results: str) -> dict:
    return {gate: {"result": results.get(gate, "success"), "outputs": {}} for gate in ACTIVE}


class Required(unittest.TestCase):
    def test_all_passed(self):
        self.assertEqual(failures("pull_request", needs()), [])

    def test_any_other_result_fails(self):
        for result in ("failure", "cancelled", "skipped"):
            for gate in ACTIVE:
                with self.subTest(gate=gate, result=result):
                    self.assertEqual(failures("pull_request", needs(**{gate: result})), [f"{gate}: {result}"])

    def test_isolation_is_skipped_outside_pull_requests(self):
        self.assertEqual(failures("push", needs(isolation="skipped")), [])
        self.assertEqual(failures("push", needs(isolation="failure")), ["isolation: failure"])
        self.assertEqual(failures("push", needs(policy="skipped")), ["policy: skipped"])

    def test_gate_list_matches_the_jobs(self):
        partial = needs()
        del partial["spec"]
        self.assertEqual(len(failures("push", partial)), 1)
        self.assertEqual(len(failures("push", needs() | {"parity": {"result": "success"}})), 1)
        self.assertFalse(ACTIVE & NOT_YET_ACTIVE.keys())


if __name__ == "__main__":
    unittest.main()
