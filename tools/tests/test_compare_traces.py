import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

import compare_traces
from trace_format import encode


def trace(out: list[float]) -> dict:
    x = encode("x", "f32", np.float32([1, 2]))
    case = {"op": "silu", "case": "a", "attrs": {}, "inputs": [x], "outputs": [encode("out", "f32", np.float32(out))]}
    producer = {"name": "lean", "version": "4.37.0", "platform": "a"}
    return {"schema": "bloodtorch.trace.v1", "producer": producer, "cases": [case]}


class Compare(unittest.TestCase):
    def test_outputs(self):
        want = trace([0.5, np.nan])
        self.assertEqual(compare_traces.compare(want, trace([0.5 + 5e-7, np.nan])), [])
        found = compare_traces.compare(want, trace([0.5, 1]))
        self.assertEqual(len(found), 1)
        self.assertIn("silu/a/out[1]: ", found[0])
        self.assertEqual(len(compare_traces.compare(want, trace([0.5 + 2e-6, np.nan]))), 1)
        self.assertEqual(len(compare_traces.compare(want, trace([0.5]))), 1)
        self.assertEqual(compare_traces.compare(want, trace([0.5 + 8e-6, np.nan]), 1e-5), [])
        self.assertEqual(len(compare_traces.compare(want, trace([0.5 + 2e-5, np.nan]), 1e-5)), 1)

    def test_half_precision_outputs_are_compared_by_value(self):
        def half(*patterns: int) -> dict:
            document = trace([0])
            document["cases"][0]["outputs"] = [encode("out", "bf16", np.uint16(patterns))]
            return document

        want = half(0x7FC0, 0x3F80, 0x0001)
        self.assertEqual(compare_traces.compare(want, half(0xFFFF, 0x3F80, 0x0001)), [], "NaN equals NaN")
        self.assertEqual(len(compare_traces.compare(want, half(0x7FC0, 0x3F81, 0x0001))), 1)
        self.assertEqual(len(compare_traces.compare(want, half(0x7FC0, 0x3F80, 0x0002))), 1)
        self.assertEqual(len(compare_traces.compare(want, half(0x7F80, 0x3F80, 0x0001))), 1)

    def test_inputs_must_be_equal(self):
        got = copy.deepcopy(trace([1]))
        got["cases"][0]["inputs"][0]["bits"][0] = "3f800001"
        self.assertEqual(compare_traces.compare(trace([1]), got), ["cases, attributes, or inputs differ"])

    def test_empty_directories_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(compare_traces.main(Path(directory), Path(directory)), 1)


if __name__ == "__main__":
    unittest.main()
