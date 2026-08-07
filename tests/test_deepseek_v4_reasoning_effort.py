#!/usr/bin/env python3
"""Tests for the fix-deepseek-v4-0731-reasoning-effort mod.

The mod ports vLLM `77434861904a9f01ea4818fe9f0c7b2a5c05686e` (PR #50580) onto
the pre-fix tokenizer sources carried by the B12X image lineage, which was built
from vLLM `30038602b71395f481ef4a6edfe4fcf8551d9c15`.

Every test patches the vendored pre-fix sources in a temp directory, imports the
result, and compares against goldens rendered by the checkpoint's own
`encoding/encoding_dsv4.py`. See `fixtures/.../PROVENANCE.md`.

Run with: python3 -m unittest tests.test_deepseek_v4_reasoning_effort -v
"""

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
MOD_DIR = PROJECT_DIR / "mods/fix-deepseek-v4-0731-reasoning-effort"
PATCHER = MOD_DIR / "patch_reasoning_effort.py"
FIXTURES = PROJECT_DIR / "tests/fixtures/deepseek-v4-0731-reasoning-effort"
PRE_FIX_SRC = FIXTURES / "vllm-30038602"
GOLDEN = FIXTURES / "golden"

MESSAGES = [{"role": "user", "content": "Hello"}]


def run_patcher(*args):
    return subprocess.run(
        [sys.executable, str(PATCHER), *[str(a) for a in args]],
        capture_output=True,
        text=True,
    )


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PatchedTokenizerCase(unittest.TestCase):
    """Base case: a fresh pre-fix tree, patched once, imported."""

    apply_patch = True
    _counter = 0

    def setUp(self):
        self.workdir = Path(tempfile.mkdtemp(prefix="dsv4-effort-"))
        self.addCleanup(shutil.rmtree, self.workdir, ignore_errors=True)
        for name in ("deepseek_v4.py", "deepseek_v4_encoding.py"):
            shutil.copy(PRE_FIX_SRC / name, self.workdir / name)
        if self.apply_patch:
            result = run_patcher(self.workdir)
            self.assertEqual(result.returncode, 0, result.stderr)

    def encoding(self):
        PatchedTokenizerCase._counter += 1
        return load_module(
            f"dsv4_encoding_{PatchedTokenizerCase._counter}",
            self.workdir / "deepseek_v4_encoding.py",
        )

    def golden(self, name):
        return (GOLDEN / f"{name}.txt").read_text()


class TestPreFixBaselineIsBroken(PatchedTokenizerCase):
    """Without the mod the pinned runtime does not serve the official forms.

    This is the condition the plan makes the mod conditional on. If upstream
    ever ships the fix in this lineage, these tests fail and the mod is no
    longer authorized.
    """

    apply_patch = False

    def test_high_renders_no_effort_prefix(self):
        encoding = self.encoding()
        prompt = encoding.encode_messages(
            list(MESSAGES), thinking_mode="thinking", reasoning_effort="high"
        )
        self.assertNotIn("Reasoning Effort:", prompt)
        self.assertNotEqual(prompt, self.golden("thinking-high"))

    def test_max_renders_the_high_text(self):
        encoding = self.encoding()
        prompt = encoding.encode_messages(
            list(MESSAGES), thinking_mode="thinking", reasoning_effort="max"
        )
        self.assertIn("Reasoning Effort: Absolute maximum", prompt)
        self.assertNotIn("Beyond maximum", prompt)
        self.assertNotEqual(prompt, self.golden("thinking-max"))

    def test_low_is_not_even_a_valid_level(self):
        encoding = self.encoding()
        with self.assertRaises(AssertionError):
            encoding.encode_messages(
                list(MESSAGES), thinking_mode="thinking", reasoning_effort="low"
            )


class TestGoldenPromptForms(PatchedTokenizerCase):
    """The patched encoder reproduces the checkpoint's official output."""

    def test_low_high_max_match_checkpoint_goldens(self):
        encoding = self.encoding()
        for case, effort in (
            ("thinking-low", "low"),
            ("thinking-high", "high"),
            ("thinking-max", "max"),
        ):
            with self.subTest(case=case):
                prompt = encoding.encode_messages(
                    list(MESSAGES), thinking_mode="thinking", reasoning_effort=effort
                )
                self.assertEqual(prompt, self.golden(case))

    def test_low_high_max_are_three_distinct_forms(self):
        encoding = self.encoding()
        rendered = [
            encoding.encode_messages(
                list(MESSAGES), thinking_mode="thinking", reasoning_effort=effort
            )
            for effort in ("low", "high", "max")
        ]
        self.assertEqual(len(set(rendered)), 3)

    def test_low_carries_no_effort_preamble(self):
        encoding = self.encoding()
        prompt = encoding.encode_messages(
            list(MESSAGES), thinking_mode="thinking", reasoning_effort="low"
        )
        self.assertNotIn("Reasoning Effort:", prompt)

    def test_high_and_max_carry_their_exact_official_prefixes(self):
        encoding = self.encoding()
        high = encoding.encode_messages(
            list(MESSAGES), thinking_mode="thinking", reasoning_effort="high"
        )
        maximum = encoding.encode_messages(
            list(MESSAGES), thinking_mode="thinking", reasoning_effort="max"
        )
        self.assertTrue(
            high.startswith(
                "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum"
            )
        )
        self.assertTrue(
            maximum.startswith("<｜begin▁of▁sentence｜>Reasoning Effort: Beyond maximum")
        )

    def test_none_defaults_to_low_and_chat_mode_is_unchanged(self):
        encoding = self.encoding()
        thinking = encoding.encode_messages(
            list(MESSAGES), thinking_mode="thinking", reasoning_effort=None
        )
        chat = encoding.encode_messages(
            list(MESSAGES), thinking_mode="chat", reasoning_effort=None
        )
        self.assertEqual(thinking, self.golden("thinking-default-none"))
        self.assertEqual(chat, self.golden("chat-none"))
        self.assertEqual(thinking, self.golden("thinking-low"))

    def test_effort_prefix_appears_only_at_conversation_start(self):
        encoding = self.encoding()
        prompt = encoding.encode_messages(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "Again"},
            ],
            thinking_mode="thinking",
            reasoning_effort="max",
        )
        self.assertEqual(prompt.count("Reasoning Effort:"), 1)


class TestInvalidEffortIsRejected(PatchedTokenizerCase):
    """An effort level outside the official set must not silently escalate."""

    def test_unknown_effort_raises_at_the_encoding_layer(self):
        encoding = self.encoding()
        for bogus in ("xhigh", "medium", "minimal", "ultra", "HIGH", "Max"):
            with self.subTest(effort=bogus):
                with self.assertRaises(AssertionError) as caught:
                    encoding.encode_messages(
                        list(MESSAGES),
                        thinking_mode="thinking",
                        reasoning_effort=bogus,
                    )
                self.assertIn("Invalid reasoning effort", str(caught.exception))

    def test_empty_effort_falls_back_to_low_not_high(self):
        """An empty string is falsy, so it takes the default — never an escalation."""
        encoding = self.encoding()
        prompt = encoding.encode_messages(
            list(MESSAGES), thinking_mode="thinking", reasoning_effort=""
        )
        self.assertEqual(prompt, self.golden("thinking-low"))

    def test_rejection_names_the_permitted_levels(self):
        encoding = self.encoding()
        with self.assertRaises(AssertionError) as caught:
            encoding.encode_messages(
                list(MESSAGES), thinking_mode="thinking", reasoning_effort="ultra"
            )
        message = str(caught.exception)
        for level in ("low", "high", "max"):
            self.assertIn(level, message)

    def test_no_bogus_effort_renders_the_max_preamble(self):
        encoding = self.encoding()
        for bogus in ("xhigh", "medium", "ultra"):
            with self.subTest(effort=bogus):
                try:
                    prompt = encoding.encode_messages(
                        list(MESSAGES),
                        thinking_mode="thinking",
                        reasoning_effort=bogus,
                    )
                except AssertionError:
                    continue
                self.assertNotIn("Reasoning Effort:", prompt)


class TestTokenizerWrapperMapping(PatchedTokenizerCase):
    """`apply_chat_template`'s OpenAI-effort mapping, ported verbatim.

    The wrapper imports `transformers` and `vllm`, which are not available
    offline, so the mapping is read out of the patched source rather than
    executed. The values asserted here are exactly upstream `77434861`'s own
    parametrised test table in `tests/tokenizers_/test_deepseek_v4.py`.
    """

    def source(self):
        return (self.workdir / "deepseek_v4.py").read_text()

    def test_low_family_no_longer_escalates_to_high(self):
        self.assertIn(
            'elif reasoning_effort in ("low", "minimal", "medium"):', self.source()
        )
        self.assertIn('reasoning_effort = "low"', self.source())

    def test_xhigh_no_longer_escalates_to_max(self):
        source = self.source()
        self.assertNotIn('elif reasoning_effort in ("max", "xhigh"):', source)
        self.assertIn('elif reasoning_effort == "max":', source)

    def test_thinking_defaults_on_when_caller_says_nothing(self):
        self.assertIn(
            'if "thinking" not in kwargs and "enable_thinking" not in kwargs:',
            self.source(),
        )

    def test_none_still_turns_thinking_off(self):
        self.assertIn('elif reasoning_effort == "none":', self.source())

    def test_patched_wrapper_still_compiles(self):
        compile(self.source(), "deepseek_v4.py", "exec")


class TestPatcherContract(PatchedTokenizerCase):
    """The mod must be safe to re-run and must refuse an unexpected runtime."""

    def test_patch_is_idempotent(self):
        first = (self.workdir / "deepseek_v4_encoding.py").read_text()
        result = run_patcher(self.workdir)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.workdir / "deepseek_v4_encoding.py").read_text(), first
        )

    def test_check_accepts_a_patched_tree(self):
        result = run_patcher("--check", self.workdir)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_check_accepts_an_unpatched_tree(self):
        clean = Path(tempfile.mkdtemp(prefix="dsv4-effort-clean-"))
        self.addCleanup(shutil.rmtree, clean, ignore_errors=True)
        for name in ("deepseek_v4.py", "deepseek_v4_encoding.py"):
            shutil.copy(PRE_FIX_SRC / name, clean / name)
        result = run_patcher("--check", clean)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_refuses_a_runtime_without_the_expected_anchors(self):
        stranger = Path(tempfile.mkdtemp(prefix="dsv4-effort-alien-"))
        self.addCleanup(shutil.rmtree, stranger, ignore_errors=True)
        (stranger / "deepseek_v4.py").write_text("# not the tokenizer\n")
        (stranger / "deepseek_v4_encoding.py").write_text("# not the encoder\n")
        result = run_patcher(stranger)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("fix-deepseek-v4-0731-reasoning-effort", result.stderr)

    def test_refuses_a_missing_target(self):
        result = run_patcher(self.workdir / "does-not-exist")
        self.assertNotEqual(result.returncode, 0)


class TestUpstreamFidelity(PatchedTokenizerCase):
    """The mod carries the upstream fix and nothing else.

    The patched files are compared byte-for-byte against `vllm-77434861`, so any
    extra edit — a stray comment, a tweaked prompt, an opinion about defaults —
    fails here rather than reaching a Spark.
    """

    UPSTREAM = FIXTURES / "vllm-77434861"

    def test_patched_files_are_byte_identical_to_upstream(self):
        for name in ("deepseek_v4.py", "deepseek_v4_encoding.py"):
            with self.subTest(file=name):
                self.assertEqual(
                    (self.workdir / name).read_text(),
                    (self.UPSTREAM / name).read_text(),
                )

    def test_pre_fix_sources_are_not_already_upstream(self):
        """Guards the plan's condition: the mod is only authorized while the
        pinned lineage still lacks the correction."""
        for name in ("deepseek_v4.py", "deepseek_v4_encoding.py"):
            with self.subTest(file=name):
                self.assertNotEqual(
                    (PRE_FIX_SRC / name).read_text(),
                    (self.UPSTREAM / name).read_text(),
                )


class TestRecipeWiring(unittest.TestCase):
    """The candidate recipe is the single ownership path for this mod."""

    def recipe_mods(self, name):
        import yaml

        recipe = yaml.safe_load((PROJECT_DIR / f"recipes/{name}.yaml").read_text())
        return recipe.get("mods") or []

    def test_candidate_recipe_applies_the_mod_exactly_once(self):
        mods = self.recipe_mods("deepseek-v4-flash-0731")
        self.assertEqual(mods.count("mods/fix-deepseek-v4-0731-reasoning-effort"), 1)

    def test_mod_follows_the_instanttensor_loader(self):
        mods = self.recipe_mods("deepseek-v4-flash-0731")
        self.assertLess(
            mods.index("mods/instanttensor-hybrid-draft-loader"),
            mods.index("mods/fix-deepseek-v4-0731-reasoning-effort"),
        )

    def test_preview_recipe_does_not_apply_the_mod(self):
        mods = self.recipe_mods("deepseek-v4-flash")
        self.assertNotIn("mods/fix-deepseek-v4-0731-reasoning-effort", mods)


if __name__ == "__main__":
    unittest.main()
