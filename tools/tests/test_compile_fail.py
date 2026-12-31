import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ci"))
import compile_fail


class Harness(unittest.TestCase):
    def problems(self, edit) -> list[str]:
        """Problems of the undeclared_service fixture after an edit."""
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / "undeclared_service"
            shutil.copytree(compile_fail.FIXTURES / fixture.name, fixture)
            edit(fixture)
            return compile_fail.problems(fixture)

    def test_a_program_that_compiles_is_reported(self):
        def edit(fixture: Path):
            header = "// Must be refused with service_wiring.\n"
            (fixture / "refused.blood").write_text(header + (fixture / "accepted.blood").read_text())

        [problem] = self.problems(edit)
        self.assertIn("expected service_wiring, got no diagnostic", problem)

    def test_another_code_is_reported(self):
        def edit(fixture: Path):
            source = (fixture / "refused.blood").read_text()
            (fixture / "refused.blood").write_text(source.replace("service_wiring", "live_view"))

        [problem] = self.problems(edit)
        self.assertIn("expected live_view, got service_wiring", problem)

    def test_a_corrected_copy_that_is_refused_is_reported(self):
        [problem] = self.problems(lambda fixture: shutil.copy(fixture / "refused.blood", fixture / "accepted.blood"))
        self.assertIn("the corrected copy does not compile", problem)

    def test_a_missing_code_is_reported(self):
        [problem] = self.problems(lambda fixture: (fixture / "refused.blood").write_text("namespace undeclared_service\n"))
        self.assertIn("must name one diagnostic code", problem)

    def test_the_unsafe_fixture_uses_the_core_manifest(self):
        manifest = (compile_fail.FIXTURES / "unsafe_core/package.blood").read_text()
        core = (compile_fail.ROOT / "lib/package.blood").read_text()
        self.assertEqual(manifest.replace("unsafe_core", "bt"), core)


if __name__ == "__main__":
    unittest.main()
