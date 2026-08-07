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

import importlib
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
MOD_DIR = PROJECT_DIR / "mods/fix-deepseek-v4-0731-reasoning-effort"
PATCHER = MOD_DIR / "patch_reasoning_effort.py"
FIXTURES = PROJECT_DIR / "tests/fixtures/deepseek-v4-0731-reasoning-effort"
PRE_FIX_SRC = FIXTURES / "vllm-30038602"
GOLDEN = FIXTURES / "golden"

MESSAGES = [{"role": "user", "content": "Hello"}]

# The public levels `apply_chat_template` accepts. Anything else is rejected.
OFFICIAL_EFFORTS = ("none", "minimal", "low", "medium", "high", "max")
REJECTED_EFFORTS = ("ultra", "xhigh", "HIGH", "Max", "highest", "", "  high  ")

# `deepseek_v4.py` imports three siblings and two third-party modules that do
# not exist offline. Standing them up is what makes the PUBLIC entry point
# executable here instead of only readable — the wrapper's own mapping is
# where an invalid effort has to be refused, so it has to actually run.
STUB_HF = '''\
class HfTokenizer:
    """Stand-in for vllm.tokenizers.hf.HfTokenizer (annotation only)."""


def get_cached_tokenizer(tokenizer):
    return tokenizer
'''

STUB_PROTOCOL = '''\
class TokenizerLike:
    """Stand-in for vllm.tokenizers.protocol.TokenizerLike (base class only)."""
'''


class FakeBaseTokenizer:
    """The minimum surface `get_deepseek_v4_tokenizer` touches on its argument."""

    vocab_size = 7

    def get_added_vocab(self):
        return {"<extra>": 7}

    def encode(self, text, add_special_tokens=False, **kwargs):
        return [len(text)]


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

    # --- the public entry point, actually executed -------------------------

    def _install_stub_modules(self):
        """Swap in the third-party modules `deepseek_v4.py` imports, then restore."""
        saved = {}

        def put(name, module):
            saved[name] = sys.modules.get(name)
            sys.modules[name] = module

        transformers = types.ModuleType("transformers")

        class TokenizersBackend:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):  # pragma: no cover
                raise NotImplementedError("offline stub")

        transformers.TokenizersBackend = TokenizersBackend
        put("transformers", transformers)

        vllm = types.ModuleType("vllm")
        vllm.__path__ = []
        entrypoints = types.ModuleType("vllm.entrypoints")
        entrypoints.__path__ = []
        chat_utils = types.ModuleType("vllm.entrypoints.chat_utils")
        chat_utils.ChatCompletionMessageParam = dict
        vllm.entrypoints = entrypoints
        entrypoints.chat_utils = chat_utils
        put("vllm", vllm)
        put("vllm.entrypoints", entrypoints)
        put("vllm.entrypoints.chat_utils", chat_utils)

        def restore():
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        self.addCleanup(restore)

    def tokenizer(self):
        """Load the patched wrapper as a package and wrap a fake tokenizer."""
        self._install_stub_modules()
        (self.workdir / "__init__.py").write_text("")
        (self.workdir / "hf.py").write_text(STUB_HF)
        (self.workdir / "protocol.py").write_text(STUB_PROTOCOL)

        PatchedTokenizerCase._counter += 1
        package = f"dsv4_pkg_{PatchedTokenizerCase._counter}"
        spec = importlib.util.spec_from_file_location(
            package,
            self.workdir / "__init__.py",
            submodule_search_locations=[str(self.workdir)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        self.addCleanup(
            lambda: [
                sys.modules.pop(name, None)
                for name in list(sys.modules)
                if name == package or name.startswith(package + ".")
            ]
        )
        spec.loader.exec_module(module)
        wrapper = importlib.import_module(f"{package}.deepseek_v4")
        return wrapper.get_deepseek_v4_tokenizer(FakeBaseTokenizer())

    def render(self, tokenizer=None, messages=None, **kwargs):
        """Render through the PUBLIC path, exactly as a served request would."""
        tokenizer = tokenizer if tokenizer is not None else self.tokenizer()
        return tokenizer.apply_chat_template(
            list(messages if messages is not None else MESSAGES),
            tokenize=False,
            **kwargs,
        )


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

    def test_public_path_silently_accepts_an_unknown_effort(self):
        """`ultra` is not refused — it is quietly rewritten to `high`."""
        prompt = self.render(thinking=True, reasoning_effort="ultra")
        self.assertNotIn("Reasoning Effort:", prompt)

    def test_public_path_silently_escalates_xhigh_to_the_max_slot(self):
        prompt = self.render(thinking=True, reasoning_effort="xhigh")
        self.assertIn("Reasoning Effort: Absolute maximum", prompt)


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


class TestPublicWrapperRenderPath(PatchedTokenizerCase):
    """The PUBLIC entry point — `apply_chat_template` — executed, not read.

    A served request never calls `encode_messages` directly; it goes through
    the wrapper, which is where an unrecognised effort used to be rewritten to
    `high` before the encoder's official-level assertion could ever see it.
    These tests drive that exact path.
    """

    def test_official_forms_render_through_the_public_path(self):
        tokenizer = self.tokenizer()
        for effort, case in (
            ("low", "thinking-low"),
            ("high", "thinking-high"),
            ("max", "thinking-max"),
        ):
            with self.subTest(effort=effort):
                self.assertEqual(
                    self.render(tokenizer, thinking=True, reasoning_effort=effort),
                    self.golden(case),
                )

    def test_minimal_and_medium_still_map_to_low(self):
        tokenizer = self.tokenizer()
        for effort in ("minimal", "medium"):
            with self.subTest(effort=effort):
                self.assertEqual(
                    self.render(tokenizer, thinking=True, reasoning_effort=effort),
                    self.golden("thinking-low"),
                )

    def test_none_turns_thinking_off_through_the_public_path(self):
        self.assertEqual(
            self.render(thinking=True, reasoning_effort="none"),
            self.golden("chat-none"),
        )

    def test_unset_effort_defaults_to_high_when_thinking(self):
        self.assertEqual(self.render(thinking=True), self.golden("thinking-high"))

    def test_thinking_off_renders_no_effort_preamble(self):
        self.assertEqual(self.render(thinking=False), self.golden("chat-none"))

    def test_invalid_effort_is_rejected_not_escalated(self):
        tokenizer = self.tokenizer()
        for bogus in REJECTED_EFFORTS:
            with self.subTest(effort=bogus):
                with self.assertRaises(ValueError) as caught:
                    self.render(tokenizer, thinking=True, reasoning_effort=bogus)
                self.assertIn("Invalid reasoning effort", str(caught.exception))

    def test_rejection_names_the_accepted_levels(self):
        with self.assertRaises(ValueError) as caught:
            self.render(thinking=True, reasoning_effort="ultra")
        message = str(caught.exception)
        for level in OFFICIAL_EFFORTS:
            self.assertIn(level, message)

    def test_rejection_happens_before_any_prompt_is_produced(self):
        """No bogus effort may return a rendered prompt at all."""
        tokenizer = self.tokenizer()
        for bogus in REJECTED_EFFORTS:
            with self.subTest(effort=bogus):
                try:
                    prompt = self.render(
                        tokenizer, thinking=True, reasoning_effort=bogus
                    )
                except ValueError:
                    continue
                self.fail(f"{bogus!r} was accepted and rendered: {prompt[:80]!r}")

    def test_every_official_level_is_accepted(self):
        tokenizer = self.tokenizer()
        for effort in OFFICIAL_EFFORTS:
            with self.subTest(effort=effort):
                self.render(tokenizer, thinking=True, reasoning_effort=effort)


class TestTokenizerWrapperMapping(PatchedTokenizerCase):
    """`apply_chat_template`'s OpenAI-effort mapping, read out of the source.

    `TestPublicWrapperRenderPath` executes this path; these assertions pin the
    mapping's *shape* so a refactor that keeps the outputs but loses the
    explicit branches is still visible. The official-level values are exactly
    upstream `77434861`'s own parametrised test table in
    `tests/tokenizers_/test_deepseek_v4.py`.
    """

    def source(self):
        return (self.workdir / "deepseek_v4.py").read_text()

    def test_unknown_effort_raises_instead_of_falling_through_to_high(self):
        source = self.source()
        self.assertIn("raise ValueError(", source)
        self.assertNotIn(
            '            else:\n                reasoning_effort = "high"\n', source
        )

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


# The one place the mod deliberately diverges from upstream `77434861`.
#
# Upstream's public mapping ends with a catch-all that rewrites every
# unrecognised effort to `high`, so `ultra` is silently escalated before
# `encode_messages`' official-level assertion can refuse it. The checkpoint
# contract this mod exists to satisfy requires rejection, so the catch-all
# becomes an explicit whitelist plus a `ValueError`. Nothing else changes, and
# the test below re-derives the whole expected file from upstream's text, so
# any *other* edit still fails.
UPSTREAM_ESCALATION_TAIL = (
    "            else:\n"
    '                reasoning_effort = "high"\n'
)

STRICT_REJECTION_TAIL = (
    '            elif reasoning_effort == "high":\n'
    '                reasoning_effort = "high"\n'
    "            else:\n"
    "                raise ValueError(\n"
    '                    f"Invalid reasoning effort: {reasoning_effort}, expected "\n'
    "                    \"one of ['none', 'minimal', 'low', 'medium', 'high', 'max']\"\n"
    "                )\n"
)


class TestUpstreamFidelity(PatchedTokenizerCase):
    """The mod carries the upstream fix plus exactly one documented deviation.

    The patched encoder is compared byte-for-byte against `vllm-77434861`. The
    patched wrapper is compared against upstream's text with the single
    substitution above applied — so any extra edit (a stray comment, a tweaked
    prompt, an opinion about defaults) fails here rather than reaching a Spark.
    """

    UPSTREAM = FIXTURES / "vllm-77434861"

    def test_patched_encoder_is_byte_identical_to_upstream(self):
        name = "deepseek_v4_encoding.py"
        self.assertEqual(
            (self.workdir / name).read_text(),
            (self.UPSTREAM / name).read_text(),
        )

    def test_patched_wrapper_is_upstream_plus_the_one_documented_deviation(self):
        upstream = (self.UPSTREAM / "deepseek_v4.py").read_text()
        self.assertEqual(
            upstream.count(UPSTREAM_ESCALATION_TAIL),
            1,
            "upstream no longer has the single silent-escalation catch-all this "
            "deviation is defined against",
        )
        expected = upstream.replace(
            UPSTREAM_ESCALATION_TAIL, STRICT_REJECTION_TAIL, 1
        )
        self.assertEqual((self.workdir / "deepseek_v4.py").read_text(), expected)

    def test_upstream_itself_would_escalate_an_invalid_effort(self):
        """Why the deviation exists, asserted rather than asserted-about."""
        self.assertIn(
            UPSTREAM_ESCALATION_TAIL, (self.UPSTREAM / "deepseek_v4.py").read_text()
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
