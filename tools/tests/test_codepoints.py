import unittest
from pathlib import Path

import codepoints
from fixtures import load


class CodepointSweep(unittest.TestCase):
    def test_assigned_ranges_skip_surrogates_and_join_runs(self):
        text = "\n".join([
            "0041;LATIN CAPITAL LETTER A;Lu;0;L;;;;;N;;;;0061;",
            "0042;LATIN CAPITAL LETTER B;Lu;0;L;;;;;N;;;;0062;",
            "D800;<Non Private Use High Surrogate, First>;Cs;0;L;;;;;N;;;;;",
            "D801;<Non Private Use High Surrogate, Last>;Cs;0;L;;;;;N;;;;;",
            "4E00;<CJK Ideograph, First>;Lo;0;L;;;;;N;;;;;",
            "4E01;<CJK Ideograph, Last>;Lo;0;L;;;;;N;;;;;",
        ])
        ranges = codepoints.assigned_ranges(text)
        self.assertEqual(ranges, [{"start": 0x41, "stop": 0x42}, {"start": 0x4E00, "stop": 0x4E01}])
        self.assertEqual(codepoints.assigned_points(ranges), [0x41, 0x42, 0x4E00, 0x4E01])

    def test_committed_sweep_has_no_differences(self):
        document = load(Path(__file__).resolve().parents[2] / "fixtures" / "tokenizer" / "codepoints.json")
        self.assertEqual(codepoints.problems_in(document), [])
        self.assertEqual(document["differences"], [])
        self.assertEqual(document["assigned"], 310341)
        self.assertEqual(document["blood_sha256"], document["reference_sha256"])
