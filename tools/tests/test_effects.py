import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ci"))
import effects


def function(name: str, clause: str, visibility: str = "pub") -> dict:
    return {"name": name, "visibility": visibility, "sig": f"{visibility} fn {name}(x: u64) -> u64{clause} fails {{ E }}"}


class Table(unittest.TestCase):
    SIGNATURES = [function("bt.add", " needs { Device, bt.Autograd }"), function("bt.size", ""), function("bt.p", " needs { Rng }", "priv")]

    def test_only_public_functions_with_effects_are_listed(self):
        rows = effects.table(self.SIGNATURES).removeprefix(effects.HEADER)
        self.assertEqual(rows, "| `bt.add` | `bt.Device`, `bt.Autograd` |\n")

    def test_a_clause_that_differs_from_the_table_is_reported(self):
        committed = effects.table(self.SIGNATURES)
        self.assertEqual(effects.table_problems(committed, committed), [])
        for name, clause in (("bt.add", " needs { Device }"), ("bt.add", ""), ("bt.size", " needs { HubIO }")):
            changed = [function(name, clause) if s["name"] == name else s for s in self.SIGNATURES]
            with self.subTest(name=name, clause=clause):
                problems = effects.table_problems(committed, effects.table(changed))
                self.assertTrue(any(f"`{name}`" in line for line in problems), problems)


class Tape(unittest.TestCase):
    RECORD = "t _blood$bt_bt.append$a8\nt blood$bt_bt.tape_copy$69\nt _blood$bt_bt.tape_input_7c84$d4\n"

    def test_tape_code_under_no_grad_is_reported(self):
        self.assertEqual(effects.tape_problems("t _blood$bt_bt.tape_output$83\n", self.RECORD), [])
        self.assertEqual(effects.tape_problems(self.RECORD, self.RECORD)[0], "effects: a NoGrad program contains bt.append")

    def test_a_search_that_finds_nothing_is_reported(self):
        self.assertEqual(len(effects.tape_problems("", "")), len(effects.TAPE))


if __name__ == "__main__":
    unittest.main()
