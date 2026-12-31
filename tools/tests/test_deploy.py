import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ci"))
from deploy import in_order, publishable


class Deploy(unittest.TestCase):
    def test_a_pending_case_stops_publication(self):
        case = {"suite": "ops", "op": "add", "case": "1"}
        self.assertTrue(publishable(json.dumps({"schema": "bloodtorch.pending.v1", "cases": []})))
        self.assertFalse(publishable(json.dumps({"schema": "bloodtorch.pending.v1", "cases": [case]})))

    def test_an_older_commit_never_replaces_a_newer_one(self):
        self.assertEqual([in_order(s) for s in ("ahead", "identical", "behind", "diverged", "")], [True, True, False, False, False])


if __name__ == "__main__":
    unittest.main()
