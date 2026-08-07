#!/usr/bin/env python3
"""Offline tests for run-recipe.py's scheduler CLI overrides.

A recipe `defaults:` key is only tunable two ways. Either it has a typed CLI
override, in which case `generate_launch_script` substitutes it INTO the
`{placeholder}` and the flag appears exactly once; or it does not, in which case
the only route left is the extra-args channel after `--`, which appends the flag
a SECOND time after the template already rendered the default. vLLM resolves the
duplicate by last-wins, so the service is configured correctly either way — the
rendered command is what becomes ambiguous, and an ambiguous command cannot be
reconstructed from the recipe.

`max_num_batched_tokens` and `max_num_seqs` are the two scheduler knobs devops
#1130 tunes, and both were in the second category. These tests pin them into the
first, and pin the duplicate WARNING that the existing overrides already emit —
without it the extra-args route stays silently ambiguous, which is the failure
mode that motivated this change.

`--max-model-len` is exercised alongside them throughout as the control: it was
already a typed override, so every assertion made about the new flags is an
assertion that they behave like a flag known to work.

Everything runs through the public `--dry-run` CLI with a fake image tag and
fake node addresses. No container, no cluster, no network.

Run with: python3 -m unittest tests.test_run_recipe_scheduler_overrides -v
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RUN_RECIPE = PROJECT_DIR / "run-recipe.py"
RECIPE = "deepseek-v4-flash-0731"

# Fakes: --dry-run never resolves either, so neither has to exist.
FAKE_IMAGE = "sha256:deadbeef"
FAKE_NODES = "10.0.0.1,10.0.0.2"

# The recipe's own committed defaults for the two knobs under test.
RECIPE_DEFAULT_BATCHED_TOKENS = "8192"
RECIPE_DEFAULT_MAX_NUM_SEQS = "8"

SCRIPT_HEADER = "=== Generated Launch Script ==="
EXECUTED_HEADER = "=== What would be executed ==="


def run_dry(*args: str) -> subprocess.CompletedProcess:
    """Invoke the public CLI in dry-run mode."""
    return subprocess.run(
        [
            "python3",
            str(RUN_RECIPE),
            RECIPE,
            "--dry-run",
            "--no-ray",
            "-t",
            FAKE_IMAGE,
            "-n",
            FAKE_NODES,
            *args,
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=120,
    )


def rendered_command(result: subprocess.CompletedProcess) -> str:
    """The vLLM command as rendered into the generated launch script.

    Sliced away from the trailing "what would be executed" narration so a flag
    echoed back in that summary can never be mistaken for a second occurrence
    in the command itself.
    """
    out = result.stdout
    assert SCRIPT_HEADER in out, f"no launch script in output:\n{out}"
    script = out.split(SCRIPT_HEADER, 1)[1]
    return script.split(EXECUTED_HEADER, 1)[0]


def count_flag(command: str, flag: str) -> int:
    """Occurrences of ``flag`` as a whole token, ignoring ``--flag=value``."""
    return len(re.findall(rf"(?<!\S){re.escape(flag)}(?=[\s=])", command))


def flag_value(command: str, flag: str) -> str:
    match = re.search(rf"(?<!\S){re.escape(flag)}[\s=]+(\S+)", command)
    assert match, f"{flag} absent from rendered command:\n{command}"
    return match.group(1)


class SchedulerOverridesAreAccepted(unittest.TestCase):
    """Each knob is a typed CLI override, like --max-model-len already is."""

    def test_max_num_batched_tokens_is_accepted(self):
        result = run_dry("--max-num-batched-tokens", "4096")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(flag_value(rendered_command(result), "--max-num-batched-tokens"), "4096")

    def test_max_num_seqs_is_accepted(self):
        result = run_dry("--max-num-seqs", "16")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(flag_value(rendered_command(result), "--max-num-seqs"), "16")

    def test_max_model_len_is_accepted(self):
        """Control: the pre-existing override this change models itself on."""
        result = run_dry("--max-model-len", "500000")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(flag_value(rendered_command(result), "--max-model-len"), "500000")


class OverridesSubstituteExactlyOnce(unittest.TestCase):
    """Substitution replaces the placeholder; it does not append a second flag."""

    def test_max_num_batched_tokens_renders_once(self):
        command = rendered_command(run_dry("--max-num-batched-tokens", "4096"))
        self.assertEqual(count_flag(command, "--max-num-batched-tokens"), 1, command)
        self.assertNotIn(RECIPE_DEFAULT_BATCHED_TOKENS, command)

    def test_max_num_seqs_renders_once(self):
        command = rendered_command(run_dry("--max-num-seqs", "16"))
        self.assertEqual(count_flag(command, "--max-num-seqs"), 1, command)

    def test_max_model_len_renders_once(self):
        """Control."""
        command = rendered_command(run_dry("--max-model-len", "500000"))
        self.assertEqual(count_flag(command, "--max-model-len"), 1, command)

    def test_all_three_together_each_render_once(self):
        command = rendered_command(
            run_dry(
                "--max-model-len",
                "500000",
                "--max-num-batched-tokens",
                "4096",
                "--max-num-seqs",
                "8",
            )
        )
        for flag in ("--max-model-len", "--max-num-batched-tokens", "--max-num-seqs"):
            self.assertEqual(count_flag(command, flag), 1, f"{flag} in:\n{command}")
        self.assertEqual(flag_value(command, "--max-model-len"), "500000")
        self.assertEqual(flag_value(command, "--max-num-batched-tokens"), "4096")
        self.assertEqual(flag_value(command, "--max-num-seqs"), "8")


class UnsetOverridesLeaveTheRecipeDefaults(unittest.TestCase):
    """Adding the flags must not change a run that does not pass them."""

    def test_defaults_render_when_no_override_is_given(self):
        command = rendered_command(run_dry())
        self.assertEqual(
            flag_value(command, "--max-num-batched-tokens"), RECIPE_DEFAULT_BATCHED_TOKENS
        )
        self.assertEqual(flag_value(command, "--max-num-seqs"), RECIPE_DEFAULT_MAX_NUM_SEQS)
        self.assertEqual(flag_value(command, "--max-model-len"), "auto")
        for flag in ("--max-model-len", "--max-num-batched-tokens", "--max-num-seqs"):
            self.assertEqual(count_flag(command, flag), 1, f"{flag} in:\n{command}")


class DuplicateDetectionCoversTheNewOverrides(unittest.TestCase):
    """An extra-args duplicate must warn, exactly as it does for --max-model-len.

    Without this the extra-args route stays silently ambiguous for the new
    flags, which is the whole defect being closed.
    """

    def test_max_num_batched_tokens_duplicate_warns(self):
        result = run_dry("--max-num-batched-tokens", "4096", "--", "--max-num-batched-tokens", "2048")
        self.assertIn("duplicates --max-num-batched-tokens override", result.stdout)

    def test_max_num_seqs_duplicate_warns(self):
        result = run_dry("--max-num-seqs", "16", "--", "--max-num-seqs", "4")
        self.assertIn("duplicates --max-num-seqs override", result.stdout)

    def test_max_model_len_duplicate_warns(self):
        """Control: the warning the new flags are being made consistent with."""
        result = run_dry("--max-model-len", "500000", "--", "--max-model-len", "250000")
        self.assertIn("duplicates --max-model-len override", result.stdout)

    def test_no_warning_when_extra_args_do_not_collide(self):
        result = run_dry("--max-num-batched-tokens", "4096", "--", "--revision", "abc123")
        self.assertNotIn("duplicates", result.stdout)


if __name__ == "__main__":
    unittest.main()
