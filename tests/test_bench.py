"""Slice B tests: SPEC.md, bin/weather CLI surface, graceful core absence.

These must pass whether or not Slice A (the latencyweather core) is merged:
usage errors and --help never import the core, and commands that need the
core either succeed (core present) or fail cleanly with exit 1 and a clear
message, no traceback, and no fabricated bench/results.json.
"""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI = REPO_ROOT / "bin" / "weather"
SPEC = REPO_ROOT / "SPEC.md"


def run_cli(*argv):
    return subprocess.run(
        [sys.executable, str(CLI), *argv],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=120,
    )


def core_present():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return importlib.util.find_spec("latencyweather") is not None


class TestSpec(unittest.TestCase):
    def test_spec_exists(self):
        self.assertTrue(SPEC.is_file(), "SPEC.md missing")

    def test_spec_covers_required_topics(self):
        text = SPEC.read_text(encoding="utf-8")
        lowered = text.lower()
        for needle in (
            "persistence",
            "herd",
            "not an ietf",
            "issued_at",
            "valid_at",
            "predicted_ms",
            "method",
            "mae",
            "rmse",
            "skill",
            "negative",
            "synthetic",
            "manipulation",
        ):
            self.assertIn(needle, lowered, "SPEC.md should mention %r" % needle)


class TestCliSurface(unittest.TestCase):
    def test_cli_exists_with_shebang(self):
        self.assertTrue(CLI.is_file(), "bin/weather missing")
        first_line = CLI.read_text(encoding="utf-8").splitlines()[0]
        self.assertTrue(first_line.startswith("#!"), "bin/weather needs a shebang")
        self.assertIn("python", first_line)

    def test_no_args_is_usage_error_exit_2(self):
        proc = run_cli()
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("usage", proc.stderr.lower())

    def test_unknown_command_is_usage_error_exit_2(self):
        proc = run_cli("hurricane")
        self.assertEqual(proc.returncode, 2, proc.stderr)

    def test_bad_option_value_is_usage_error_exit_2(self):
        proc = run_cli("bench", "--duration", "-5")
        self.assertEqual(proc.returncode, 2, proc.stderr)

    def test_help_exit_0_lists_commands(self):
        proc = run_cli("--help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for command in ("demo", "bench", "forecast"):
            self.assertIn(command, proc.stdout)


class TestGracefulWithoutCore(unittest.TestCase):
    def test_demo_graceful(self):
        proc = run_cli("demo")
        self.assertNotIn("Traceback", proc.stderr)
        if core_present():
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("synthetic", proc.stdout.lower())
        else:
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("core", proc.stderr.lower())
            self.assertIn("not available", proc.stderr.lower())

    def test_forecast_graceful(self):
        proc = run_cli("forecast")
        self.assertNotIn("Traceback", proc.stderr)
        if core_present():
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("predicted_ms", proc.stdout)
        else:
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("not available", proc.stderr.lower())

    def test_bench_without_core_fabricates_nothing(self):
        if core_present():
            self.skipTest("core present; bench writes real results at integration")
        results = REPO_ROOT / "bench" / "results.json"
        existed_before = results.exists()
        proc = run_cli("bench")
        self.assertNotIn("Traceback", proc.stderr)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn("not available", proc.stderr.lower())
        self.assertEqual(
            results.exists(),
            existed_before,
            "bench must not fabricate bench/results.json without the core",
        )


if __name__ == "__main__":
    unittest.main()
