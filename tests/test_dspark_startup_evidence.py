#!/usr/bin/env python3
"""Offline tests for tools/check-dspark-startup-evidence.py.

The gate exists because both DSpark failures it looks for are SILENT: the
server starts, answers, and is simply slow. So the tests assert the exit code
rather than the wording -- a pass must be 0 and every missing-or-wrong class
must be non-zero, because that exit code is what a launch procedure keys on.

Run with: python3 -m unittest tests.test_dspark_startup_evidence -v
"""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
CHECKER = PROJECT_DIR / "tools/check-dspark-startup-evidence.py"

STAGES = ("mtp.0", "mtp.1", "mtp.2")

PREAMBLE = [
    "INFO 08-07 05:10:01 config.py:1284] Speculative config: method='dspark', "
    "num_speculative_tokens=5, draft_sample_method='probabilistic'",
    "INFO 08-07 05:10:02 loader.py:88] Loading target weights with load-format "
    "instanttensor, quantization: modelopt_fp4",
]


def expert_lines(stage, families=("routed", "shared")):
    lines = []
    if "routed" in families:
        lines.append(
            f"INFO 08-07 05:10:11 dspark.py:212] {stage}: routed_experts "
            "loaded (w1/w2/w3 mapped, 64 experts)"
        )
    if "shared" in families:
        lines.append(
            f"INFO 08-07 05:10:11 dspark.py:219] {stage}: shared_experts "
            "loaded (w1/w3 mapped)"
        )
    return lines


def build_log(draft_quant="mxfp4", stage_families=None, drop_quant_line=False):
    """A synthetic startup log with exactly the evidence asked for."""
    stage_families = stage_families or {stage: ("routed", "shared") for stage in STAGES}
    lines = list(PREAMBLE)
    if not drop_quant_line:
        lines.append(
            "INFO 08-07 05:10:09 dspark.py:141] DSpark draft quantization: "
            f"{draft_quant}"
        )
    for stage, families in stage_families.items():
        lines.extend(expert_lines(stage, families))
    lines.append("INFO 08-07 05:12:44 api_server.py:1701] Starting vLLM API server")
    return "\n".join(lines) + "\n"


def run_checker(log_text, *args):
    return subprocess.run(
        [sys.executable, str(CHECKER), *args],
        input=log_text,
        capture_output=True,
        text=True,
    )


class EvidenceCase(unittest.TestCase):
    def assertPasses(self, log_text, message=""):
        result = run_checker(log_text)
        self.assertEqual(result.returncode, 0, message or result.stdout + result.stderr)
        return result

    def assertRefuses(self, log_text, *, naming):
        result = run_checker(log_text)
        self.assertNotEqual(
            result.returncode, 0, f"gate accepted a log missing {naming}"
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn(naming, result.stdout + result.stderr)
        return result


class TestCompleteEvidencePasses(EvidenceCase):
    def test_full_evidence_on_the_native_path_passes(self):
        result = self.assertPasses(build_log())
        self.assertIn("intended path", result.stdout)

    def test_every_native_quantization_value_is_accepted(self):
        for quant in ("mxfp4", "fp8", "MXFP4"):
            with self.subTest(quant=quant):
                self.assertPasses(build_log(draft_quant=quant))


class TestDraftQuantizationEvidence(EvidenceCase):
    """Slow path 2: the draft inheriting the target's ModelOpt NVFP4 path."""

    def test_absent_quantization_evidence_is_refused(self):
        self.assertRefuses(build_log(drop_quant_line=True), naming="draft_quantization")

    def test_target_inherited_nvfp4_is_refused(self):
        result = self.assertRefuses(
            build_log(draft_quant="nvfp4"), naming="draft_quantization"
        )
        self.assertIn("nvfp4", result.stdout)

    def test_every_target_inherited_value_is_refused(self):
        for quant in ("nvfp4", "modelopt", "modelopt_fp4", "modelopt_nvfp4"):
            with self.subTest(quant=quant):
                self.assertRefuses(
                    build_log(draft_quant=quant), naming="draft_quantization"
                )

    def test_an_unrecognised_quantization_is_refused_too(self):
        """Fail closed: not-native is as bad as known-wrong."""
        self.assertRefuses(build_log(draft_quant="int4"), naming="draft_quantization")

    def test_the_targets_own_nvfp4_line_is_not_mistaken_for_the_draft(self):
        """PREAMBLE reports the TARGET on modelopt_fp4 in every log here."""
        self.assertPasses(build_log())


class TestExpertFamilyEvidence(EvidenceCase):
    """Slow path 1: missing shared-expert w1/w3 mappings on a DSpark stage."""

    def test_missing_shared_family_on_any_stage_is_refused(self):
        for stage in STAGES:
            with self.subTest(stage=stage):
                families = {s: ("routed", "shared") for s in STAGES}
                families[stage] = ("routed",)
                self.assertRefuses(
                    build_log(stage_families=families),
                    naming=f"{stage}:shared_experts",
                )

    def test_missing_routed_family_on_any_stage_is_refused(self):
        for stage in STAGES:
            with self.subTest(stage=stage):
                families = {s: ("routed", "shared") for s in STAGES}
                families[stage] = ("shared",)
                self.assertRefuses(
                    build_log(stage_families=families),
                    naming=f"{stage}:routed_experts",
                )

    def test_an_entirely_absent_stage_is_refused(self):
        families = {s: ("routed", "shared") for s in STAGES if s != "mtp.2"}
        result = self.assertRefuses(
            build_log(stage_families=families), naming="mtp.2:routed_experts"
        )
        self.assertIn("absent entirely", result.stdout)

    def test_two_stages_do_not_cover_for_the_third(self):
        """mtp.0 and mtp.1 being perfect must not make mtp.2 pass."""
        families = {"mtp.0": ("routed", "shared"), "mtp.1": ("routed", "shared")}
        self.assertRefuses(
            build_log(stage_families=families), naming="mtp.2:shared_experts"
        )


class TestFailsClosedOnNoEvidenceAtAll(EvidenceCase):
    def test_an_empty_log_is_refused(self):
        result = run_checker("")
        self.assertEqual(result.returncode, 1)

    def test_a_successful_looking_log_with_no_dspark_lines_is_refused(self):
        result = run_checker(
            "INFO 08-07 05:12:44 api_server.py:1701] Starting vLLM API server\n"
            "INFO 08-07 05:12:44 api_server.py:1720] Route: /v1/chat/completions\n"
        )
        self.assertEqual(result.returncode, 1)


class TestReportingAndInputs(EvidenceCase):
    def test_json_verdict_lists_every_required_check(self):
        result = run_checker(build_log(), "--json")
        self.assertEqual(result.returncode, 0)
        verdict = json.loads(result.stdout)
        self.assertTrue(verdict["ok"])
        names = {check["name"] for check in verdict["checks"]}
        expected = {"draft_quantization"} | {
            f"{stage}:{family}_experts"
            for stage in STAGES
            for family in ("routed", "shared")
        }
        self.assertEqual(names, expected)

    def test_json_verdict_marks_the_failing_check(self):
        families = {s: ("routed", "shared") for s in STAGES}
        families["mtp.1"] = ("routed",)
        result = run_checker(build_log(stage_families=families), "--json")
        self.assertEqual(result.returncode, 1)
        verdict = json.loads(result.stdout)
        self.assertFalse(verdict["ok"])
        failed = {c["name"] for c in verdict["checks"] if not c["ok"]}
        self.assertEqual(failed, {"mtp.1:shared_experts"})

    def test_log_can_be_read_from_a_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as handle:
            handle.write(build_log())
            path = handle.name
        self.addCleanup(Path(path).unlink)
        result = subprocess.run(
            [sys.executable, str(CHECKER), "--log", path],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_an_unreadable_log_is_a_usage_error_not_a_pass(self):
        result = subprocess.run(
            [sys.executable, str(CHECKER), "--log", "/nonexistent/startup.log"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)


class TestContractOverride(EvidenceCase):
    """The contract is retargetable without editing the checker."""

    def write_contract(self, payload):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as handle:
            handle.write(json.dumps(payload))
            path = handle.name
        self.addCleanup(Path(path).unlink)
        return path

    def test_an_override_can_retarget_the_stage_list(self):
        path = self.write_contract({"mtp_stages": ["mtp.0", "mtp.1", "mtp.2", "mtp.3"]})
        result = run_checker(build_log(), "--contract", path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("mtp.3:shared_experts", result.stdout)

    def test_an_override_cannot_silently_disable_a_check(self):
        path = self.write_contract({"expert_families": {}})
        result = run_checker(build_log(), "--contract", path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("nothing would be checked", result.stderr)

    def test_an_unknown_contract_key_is_a_usage_error(self):
        path = self.write_contract({"mtp_stagez": ["mtp.0"]})
        result = run_checker(build_log(), "--contract", path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown key", result.stderr)

    def test_a_quant_pattern_without_a_value_group_is_rejected(self):
        path = self.write_contract({"draft_quant_patterns": [r"draft quantization"]})
        result = run_checker(build_log(), "--contract", path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("value", result.stderr)


class TestSingleLineConfigDumpAttribution(EvidenceCase):
    """Regression: a value from OUTSIDE the speculative group is not the draft's.

    The observed 0731 build prints one engine-config line holding the
    speculative group and the target's own fields side by side. An anchor like
    `dspark` reached past the closing paren and reported `quantization=...`,
    a TARGET field, as the draft's resolved path -- a false OK for evidence the
    gate never actually read.
    """

    CONFIG_DUMP = (
        "INFO 08-07 11:13:48 [core.py:116] Initializing a V1 LLM engine with "
        "config: model='/snap', speculative_config=SpeculativeConfig("
        "method='dspark', model='/snap', num_spec_tokens=5), tokenizer='/snap', "
        "quantization={quant}, quantization_config=None, seed=0"
    )

    def test_a_target_field_past_the_speculative_group_is_not_read_as_the_draft(self):
        """Even a NATIVE-looking target value must not satisfy the draft check."""
        log = self.CONFIG_DUMP.format(quant="fp8") + "\n"
        result = run_checker(log)
        self.assertEqual(result.returncode, 1)
        self.assertIn("draft_quantization", result.stdout + result.stderr)
        self.assertIn("no DRAFT-SCOPED", result.stdout)

    def test_a_target_nvfp4_field_does_not_taint_a_real_draft_line(self):
        """The converse: a genuine draft line still decides the check."""
        log = self.CONFIG_DUMP.format(quant="modelopt_fp4") + "\n" + build_log()
        result = run_checker(log)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_anchoring_on_the_field_itself_does_not_rescue_a_target_value(self):
        """Retargeting the pattern must not be a way around draft-scoping.

        Anchoring directly on `quantization=` was the first attempt at reading
        this line. It shortens the span past the closing paren, but the value
        is still a TARGET field -- so `draft_scope_markers` refuses it too.
        """
        path = write_json_contract(
            self,
            {
                "draft_quant_patterns": [r"\bquantization=(?P<value>[A-Za-z0-9_.+-]+)"],
                "native_draft_quant": ["deepseek_v4_fp8"],
            },
        )
        log = self.CONFIG_DUMP.format(quant="deepseek_v4_fp8") + "\n"
        result = run_checker(log, "--contract", path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("no DRAFT-SCOPED", result.stdout)


def write_json_contract(case, payload):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        handle.write(json.dumps(payload))
        path = handle.name
    case.addCleanup(Path(path).unlink)
    return path


COUNT_CONTRACT = {
    "mtp_stages": [],
    "draft_param_count": {
        "pattern": r"DSpark draft model loaded:\s*(?P<value>\d+)\s*params",
        "expected": 97,
    },
}


class TestDraftParamCountCoverage(EvidenceCase):
    """Coverage by exact total, for builds with no per-stage lines."""

    def log_with_count(self, count):
        return (
            "INFO 08-07 11:13:49 dspark.py:141] DSpark draft quantization: mxfp4\n"
            f"INFO 08-07 11:14:48 [dspark.py:542] DSpark draft model loaded: {count} params\n"
        )

    def test_the_expected_total_passes(self):
        path = write_json_contract(self, COUNT_CONTRACT)
        result = run_checker(self.log_with_count(97), "--contract", path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_a_short_total_is_refused(self):
        """91 is the missing-shared-w1/w3 count; 85 the missing-routed one."""
        path = write_json_contract(self, COUNT_CONTRACT)
        for count in (91, 85, 0):
            with self.subTest(count=count):
                result = run_checker(self.log_with_count(count), "--contract", path)
                self.assertEqual(result.returncode, 1)
                self.assertIn("draft_param_count", result.stdout + result.stderr)

    def test_an_absent_count_line_is_refused(self):
        path = write_json_contract(self, COUNT_CONTRACT)
        result = run_checker(
            "INFO 08-07 11:13:49 dspark.py:141] DSpark draft quantization: mxfp4\n",
            "--contract",
            path,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("never reported a loaded-parameter total", result.stdout)

    def test_one_good_report_does_not_cover_a_bad_one(self):
        """Both TP ranks in one captured log: either being short must fail."""
        path = write_json_contract(self, COUNT_CONTRACT)
        log = (
            "INFO 08-07 11:13:49 dspark.py:141] DSpark draft quantization: mxfp4\n"
            "(Worker_TP0) INFO [dspark.py:542] DSpark draft model loaded: 97 params\n"
            "(Worker_TP1) INFO [dspark.py:542] DSpark draft model loaded: 91 params\n"
        )
        result = run_checker(log, "--contract", path)
        self.assertEqual(result.returncode, 1)

    def test_dropping_the_stage_list_without_a_count_is_a_usage_error(self):
        """Emptying mtp_stages must not silently delete expert coverage."""
        path = write_json_contract(self, {"mtp_stages": []})
        result = run_checker(build_log(), "--contract", path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("would not be checked at all", result.stderr)

    def test_a_count_pattern_without_a_value_group_is_rejected(self):
        path = write_json_contract(
            self,
            {"mtp_stages": [], "draft_param_count": {"pattern": r"loaded: \d+", "expected": 97}},
        )
        result = run_checker(build_log(), "--contract", path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("value", result.stderr)


class TestRequiredAndForbiddenEvidence(EvidenceCase):
    def test_a_missing_required_line_is_refused(self):
        path = write_json_contract(
            self, {"required_evidence": {"b12x_experts": "Using B12xExperts"}}
        )
        result = run_checker(build_log(), "--contract", path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("required:b12x_experts", result.stdout + result.stderr)

    def test_a_present_required_line_passes(self):
        path = write_json_contract(
            self, {"required_evidence": {"b12x_experts": "Using B12xExperts"}}
        )
        log = build_log() + "INFO [mxfp4.py:1834] Using B12xExperts\n"
        result = run_checker(log, "--contract", path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_a_forbidden_signature_vetoes_an_otherwise_complete_log(self):
        path = write_json_contract(
            self, {"forbidden_evidence": {"nvfp4": r"(?i)\bnvfp4\b|\bmodelopt"}}
        )
        log = build_log() + "WARNING [loader.py] scales resolved via modelopt_fp4\n"
        result = run_checker(log, "--contract", path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("forbidden:nvfp4", result.stdout + result.stderr)

    def test_a_forbidden_pattern_alone_cannot_carry_an_empty_log(self):
        """Absence of a bad line is never, by itself, a pass."""
        path = write_json_contract(
            self, {"forbidden_evidence": {"nvfp4": r"(?i)\bnvfp4\b"}}
        )
        result = run_checker("", "--contract", path)
        self.assertEqual(result.returncode, 1)


class TestDraftScopeIsEnforced(EvidenceCase):
    """A field the engine prints about the TARGET is never the draft's.

    This is the finding that made the first contract inadmissible: it anchored
    on the engine's bare `quantization=` field, which sits OUTSIDE
    `SpeculativeConfig(...)`. The value looked native, so the gate passed --
    having never read draft-scoped evidence at all.
    """

    ENGINE_LINE = (
        "INFO [core.py:116] Initializing a V1 LLM engine with config: "
        "model='/snap', speculative_config=SpeculativeConfig(method='dspark', "
        "num_spec_tokens=5), quantization=deepseek_v4_fp8, seed=0"
    )

    def test_a_bare_quantization_anchor_cannot_satisfy_the_draft_check(self):
        path = write_json_contract(
            self,
            {
                "draft_quant_patterns": [r"\bquantization=(?P<value>[A-Za-z0-9_.+-]+)"],
                "native_draft_quant": ["deepseek_v4_fp8"],
            },
        )
        result = run_checker(self.ENGINE_LINE + "\n" + build_log(), "--contract", path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("no DRAFT-SCOPED", result.stdout)

    def test_a_draft_scoped_anchor_on_the_same_value_is_accepted(self):
        instrumented = (
            "INFO [dspark_evidence] DSpark draft stage mtp.0 routed_experts "
            "quantization: method=Mxfp4MoEMethod expert_dtype=fp4\n"
        )
        path = write_json_contract(
            self,
            {
                "draft_quant_patterns": [
                    r"DSpark draft stage \S+ routed_experts quantization:"
                    r"[^\n]*?\bmethod=(?P<value>[A-Za-z0-9_.]+)"
                ],
                "native_draft_quant": ["Mxfp4MoEMethod"],
            },
        )
        result = run_checker(
            self.ENGINE_LINE + "\n" + instrumented + build_log(), "--contract", path
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_a_field_name_cannot_be_nominated_as_a_scope_marker(self):
        """The bypass: pattern `quantization=` + marker `quantization`.

        With arbitrary markers allowed, that pair accepted a TARGET-only line
        and returned ok — the exact mis-attribution the gate exists to refuse.
        Markers may NARROW the approved set but never widen it.
        """
        path = write_json_contract(
            self,
            {
                "draft_quant_patterns": [r"quantization=(?P<value>[A-Za-z0-9_.]+)"],
                "draft_scope_markers": ["quantization"],
                "native_draft_quant": ["deepseek_v4_fp8"],
            },
        )
        result = run_checker(self.ENGINE_LINE + "\n", "--contract", path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("may narrow the approved set but not widen it", result.stderr)
        self.assertIn("quantization", result.stderr)

    def test_every_unapproved_marker_is_refused(self):
        for marker in ("quantization", "config", "model", "engine", "quant", ""):
            with self.subTest(marker=marker):
                path = write_json_contract(self, {"draft_scope_markers": [marker]})
                result = run_checker(build_log(), "--contract", path)
                self.assertEqual(result.returncode, 2)

    def test_the_approved_set_may_be_narrowed(self):
        """The shipped contracts use a subset; that must stay legal."""
        for subset in (["dspark", "draft"], ["draft"], ["speculative", "speculator"]):
            with self.subTest(subset=subset):
                path = write_json_contract(self, {"draft_scope_markers": subset})
                result = run_checker(build_log(), "--contract", path)
                self.assertNotEqual(result.returncode, 2, result.stderr)

    def test_a_marker_is_a_bounded_token_not_a_substring(self):
        """`draft` must not be satisfied inside a larger identifier."""
        log = (
            "INFO [x.py:1] redraft_config quantization: mxfp4\n"
            "INFO [x.py:2] draftsman_quantization=mxfp4\n"
        )
        path = write_json_contract(
            self,
            {
                "draft_quant_patterns": [
                    r"(?i)redraft_config quantization:\s*(?P<value>\w+)",
                    r"(?i)draftsman_quantization=(?P<value>\w+)",
                ],
                "draft_scope_markers": ["draft"],
            },
        )
        result = run_checker(log, "--contract", path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("no DRAFT-SCOPED", result.stdout)

    def test_a_marker_inside_a_UNICODE_identifier_is_not_a_token(self):
        """A marker embedded in a larger identifier is not a token.

        Two boundary rules failed here in turn. `[0-9A-Za-z_]` let `é` through;
        `\\w` then let through what it does not cover — combining marks (Mn)
        and connector punctuation (Pc) other than `_` — even though both
        continue a Python identifier. The cases below are DECOMPOSED and
        literal: `draft` + U+0308, not a precomposed `ä`.
        """
        cases = {
            "latin-1 accent": "drafté_quantization=mxfp4",
            "sharp s": "draftß_quantization=mxfp4",
            "cyrillic": "draftд_quantization=mxfp4",
            "leading non-ascii": "üdraft_quantization=mxfp4",
            # U+0308 COMBINING DIAERESIS: category Mn, excluded by \\w, but a
            # valid identifier continuation.
            "decomposed combining diaeresis": "draft\u0308_quantization=mxfp4",
            "decomposed combining acute": "draft\u0301_quantization=mxfp4",
            # U+203F UNDERTIE: category Pc, excluded by \\w, also a valid
            # identifier continuation.
            "connector undertie": "draft\u203fquantization=mxfp4",
            "connector before the marker": "quantization\u203fdraft_x=mxfp4",
        }
        for name, line in cases.items():
            with self.subTest(case=name):
                path = write_json_contract(
                    self,
                    {
                        "draft_quant_patterns": [
                            r"(?i)\w*_?quantization=(?P<value>\w+)"
                        ],
                        "draft_scope_markers": ["draft"],
                    },
                )
                result = run_checker(f"INFO [x.py:1] {line}\n", "--contract", path)
                self.assertEqual(result.returncode, 1, f"{line} was accepted")
                self.assertIn("no DRAFT-SCOPED", result.stdout)

    def test_genuine_separators_still_delimit_a_marker(self):
        """The rule must not become so strict that real markers stop matching."""
        import importlib.util

        spec = importlib.util.spec_from_file_location("checker_mod", CHECKER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        contains = module._marker_finder(["draft"])

        for text in ("DSpark draft quantization: ", "draft=", "(draft)", "draft",
                     "[draft] ", "a draft, ", "draft\tvalue", "x-draft-y"):
            with self.subTest(accept=text):
                self.assertTrue(contains(text), f"{text!r} should contain a marker")

        for text in ("drafté_q", "draft\u0308_q", "draft\u203fq", "redraft_config",
                     "draftsman", "1draft", "draft9"):
            with self.subTest(reject=text):
                self.assertFalse(contains(text), f"{text!r} must not count")

    def test_a_genuine_bounded_marker_still_matches(self):
        log = "INFO [x.py:1] DSpark draft quantization: mxfp4\n"
        path = write_json_contract(
            self,
            {
                "draft_quant_patterns": [
                    r"(?i)draft quantization:\s*(?P<value>\w+)"
                ],
                "draft_scope_markers": ["draft"],
                "mtp_stages": [],
                "draft_param_count": {
                    "pattern": r"loaded:\s*(?P<value>\d+)",
                    "expected": 97,
                },
            },
        )
        result = run_checker(log + "loaded: 97\n", "--contract", path)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_emptying_the_scope_markers_is_a_usage_error(self):
        path = write_json_contract(self, {"draft_scope_markers": []})
        result = run_checker(build_log(), "--contract", path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("draft_scope_markers is empty", result.stderr)


class TestMalformedContractsAreUsageErrors(EvidenceCase):
    """A contract that cannot be used must exit 2, never traceback or exit 1."""

    CASES = {
        "list-not-list": {"native_draft_quant": "mxfp4"},
        "list-of-nonstr": {"native_draft_quant": ["mxfp4", 4]},
        "markers-not-list": {"draft_scope_markers": {"a": "b"}},
        "stages-not-list": {"mtp_stages": "mtp.0"},
        "families-not-map": {"expert_families": ["routed"]},
        "families-nonstr-value": {"expert_families": {"routed": 5}},
        "required-not-map": {"required_evidence": ["a"]},
        "forbidden-nonstr-value": {"forbidden_evidence": {"a": None}},
        "patterns-not-list": {"draft_quant_patterns": "(?P<value>x)"},
        "count-not-map": {"mtp_stages": [], "draft_param_count": 97},
        "count-missing-expected": {"mtp_stages": [], "draft_param_count": {"pattern": "(?P<value>\\d+)"}},
        "count-expected-not-int": {
            "mtp_stages": [],
            "draft_param_count": {"pattern": "(?P<value>\\d+)", "expected": "97"},
        },
        "count-expected-bool": {
            "mtp_stages": [],
            "draft_param_count": {"pattern": "(?P<value>\\d+)", "expected": True},
        },
        "count-expected-zero": {
            "mtp_stages": [],
            "draft_param_count": {"pattern": "(?P<value>\\d+)", "expected": 0},
        },
        "count-pattern-not-str": {
            "mtp_stages": [],
            "draft_param_count": {"pattern": 5, "expected": 97},
        },
        "per-stage-not-map": {"per_stage_method": ["pattern"]},
        "per-stage-missing-pattern": {"per_stage_method": {"native_family": "routed"}},
        "per-stage-pattern-not-str": {"per_stage_method": {"pattern": 5}},
        "per-stage-no-stage-token": {
            "per_stage_method": {"pattern": "{family} (?P<value>x)"}
        },
        "per-stage-no-family-token": {
            "per_stage_method": {"pattern": "{stage} (?P<value>x)"}
        },
        # A bad regex or a missing capture group must be caught while the
        # contract is validated, not raised from inside a check.
        "per-stage-bad-regex": {
            "per_stage_method": {"pattern": "{stage} {family} ([unclosed (?P<value>x)"}
        },
        "per-stage-no-value-group": {
            "per_stage_method": {"pattern": "{stage} {family} method=\\w+"}
        },
        "per-stage-unknown-native-family": {
            "per_stage_method": {
                "pattern": "{stage} {family} (?P<value>x)",
                "native_family": "nope",
            }
        },
        "per-stage-native-family-not-str": {
            "per_stage_method": {
                "pattern": "{stage} {family} (?P<value>x)",
                "native_family": 5,
            }
        },
        "per-stage-fields-not-map": {
            "per_stage_method": {
                "pattern": "{stage} {family} (?P<value>x)",
                "native_family": "routed",
                "native_field_patterns": ["scale_block=32"],
            }
        },
        "per-stage-fields-nonstr": {
            "per_stage_method": {
                "pattern": "{stage} {family} (?P<value>x)",
                "native_family": "routed",
                "native_field_patterns": {"scale_block": 32},
            }
        },
        "per-stage-fields-bad-regex": {
            "per_stage_method": {
                "pattern": "{stage} {family} (?P<value>x)",
                "native_family": "routed",
                "native_field_patterns": {"scale_block": "([unclosed"},
            }
        },
        "per-stage-fields-without-native-family": {
            "per_stage_method": {
                "pattern": "{stage} {family} (?P<value>x)",
                "native_field_patterns": {"scale_block": "scale_block=32"},
            }
        },
        "unresolved-values-empty": {"unresolved_values": []},
        "unresolved-values-not-list": {"unresolved_values": "UNKNOWN"},
    }

    def test_every_malformed_contract_is_exit_2_with_a_message(self):
        for name, payload in self.CASES.items():
            with self.subTest(case=name):
                path = write_json_contract(self, payload)
                result = run_checker(build_log(), "--contract", path)
                self.assertEqual(
                    result.returncode,
                    2,
                    f"{name}: expected usage error, got {result.returncode}\n"
                    f"{result.stdout}{result.stderr}",
                )
                self.assertIn("[dspark-startup-evidence ERROR]", result.stderr)
                self.assertNotIn("Traceback", result.stderr)


class TestOptionalCaptureGroupsFailUnderControl(EvidenceCase):
    """A group that matches while capturing nothing must not raise.

    `(?P<value>x)?` satisfies the "has a value group" validation, then hands
    the checks a None. Every capture site has to treat that as absent evidence
    and fail on the documented path, never with a traceback.
    """

    STAGE_LINES = (
        "DSpark draft stage mtp.0 routed_experts quantization: method=X\n"
        "DSpark draft stage mtp.0 shared_experts quantization: method=Y\n"
    )

    def assertControlledFailure(self, result, naming):
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(naming, result.stdout + result.stderr)

    def test_an_optional_per_stage_capture_is_missing_evidence_not_a_crash(self):
        path = write_json_contract(
            self,
            {
                "per_stage_method": {
                    "pattern": (
                        r"DSpark draft stage {stage} {family}_experts "
                        r"quantization:(?P<value>Mxfp4MoEMethod)?"
                    ),
                    "native_family": "routed",
                },
            },
        )
        result = run_checker(self.STAGE_LINES, "--contract", path)
        self.assertControlledFailure(result, "mtp.0:routed_method")
        self.assertIn("captured no method", result.stdout)

    def test_an_optional_draft_quant_capture_is_missing_evidence(self):
        path = write_json_contract(
            self,
            {"draft_quant_patterns": [r"DSpark draft[^\n]*?method=(?P<value>never)?"]},
        )
        result = run_checker(self.STAGE_LINES, "--contract", path)
        self.assertControlledFailure(result, "draft_quantization")

    def test_an_optional_param_count_capture_is_missing_evidence(self):
        path = write_json_contract(
            self,
            {
                "mtp_stages": [],
                "draft_param_count": {
                    "pattern": r"DSpark draft model loaded:(?P<value>\d+)?",
                    "expected": 97,
                },
            },
        )
        result = run_checker(
            "INFO [dspark.py:542] DSpark draft model loaded: no idea params\n",
            "--contract",
            path,
        )
        self.assertControlledFailure(result, "draft_param_count")


class TestShippedContractsStayFailClosed(EvidenceCase):
    """The committed 0731 contracts must not degrade into rubber stamps."""

    CONTRACTS = (
        PROJECT_DIR / "tools/dspark-evidence-0731-engine.yaml",
        PROJECT_DIR / "tools/dspark-evidence-0731-worker.yaml",
    )
    FIXTURE = PROJECT_DIR / "tests/fixtures/dspark-param-count-0731.json"
    MOD = PROJECT_DIR / "mods/dspark-draft-quant-evidence"

    def setUp(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML unavailable; shipped contracts are YAML")

    def test_each_shipped_contract_refuses_an_empty_log(self):
        for contract in self.CONTRACTS:
            with self.subTest(contract=contract.name):
                self.assertTrue(contract.is_file(), f"{contract} is missing")
                result = run_checker("", "--contract", str(contract))
                self.assertEqual(
                    result.returncode, 1, "a shipped contract accepted an empty log"
                )

    def test_each_shipped_contract_refuses_a_healthy_looking_but_silent_log(self):
        quiet = (
            "INFO 08-07 11:17:30 [api_server.py:1701] Starting vLLM API server\n"
            "INFO 08-07 11:17:30 [api_server.py:1720] Route: /v1/chat/completions\n"
            "INFO 08-07 11:17:30 [launcher.py:41] Application startup complete.\n"
        )
        for contract in self.CONTRACTS:
            with self.subTest(contract=contract.name):
                result = run_checker(quiet, "--contract", str(contract))
                self.assertEqual(result.returncode, 1)

    def test_each_shipped_contract_refuses_a_STOCK_uninstrumented_log(self):
        """The whole point: an uninstrumented image cannot evidence the draft.

        This is the shape of the real candidate log before the mod: DSpark is
        clearly running and the draft clearly loaded, but nothing anywhere
        states the DRAFT's resolved quantization.
        """
        stock = (
            "INFO [config.py:775] Detected quantization_config.scale_fmt=ue8m0; "
            "enabling UE8M0 for DeepGEMM.\n"
            "INFO [core.py:116] config: speculative_config=SpeculativeConfig("
            "method='dspark', num_spec_tokens=5), quantization=deepseek_v4_fp8\n"
            "(Worker_TP0) INFO [quant_config.py:75] DeepSeek V4 expert_dtype "
            "resolved to 'fp4'\n"
            "(Worker_TP0) INFO [mxfp4.py:1834] Using B12xExperts\n"
            "(Worker_TP0) WARNING [b12x_moe.py:810] B12X MoE force-A8 enabled: "
            "using quant_mode=w4a8_mx for E8M0 FP4 weights.\n"
            "(Worker_TP0) INFO [dspark.py:542] DSpark draft model loaded: 97 params\n"
            "(Worker_TP0) INFO [speculator.py:188] Capturing model for DSpark "
            "speculator...\n"
        )
        for contract in self.CONTRACTS:
            with self.subTest(contract=contract.name):
                result = run_checker(stock, "--contract", str(contract))
                self.assertEqual(
                    result.returncode,
                    1,
                    "a shipped contract accepted a log with no draft-scoped "
                    "quantization evidence",
                )
                self.assertIn("draft_quantization", result.stdout + result.stderr)

    def test_the_instrumentation_mod_the_contracts_require_exists(self):
        self.assertTrue((self.MOD / "run.sh").is_file(), f"{self.MOD}/run.sh missing")
        self.assertTrue(
            (self.MOD / "patch_draft_quant_evidence.py").is_file(),
            "instrumentation patcher missing",
        )

    def test_each_shipped_contract_matches_the_derived_fixture(self):
        """`expected` is derived, and the two contracts cannot drift apart."""
        import yaml

        fixture = json.loads(self.FIXTURE.read_text())
        derived = fixture["expected_param_count"]
        # The number is only usable if a defect would change it.
        self.assertNotEqual(derived, fixture["counterfactual_missing_shared_w1w3"])
        self.assertNotEqual(derived, fixture["counterfactual_missing_routed_mapping"])
        self.assertEqual(fixture["silently_skipped_routed_weights"], 0)

        for contract in self.CONTRACTS:
            with self.subTest(contract=contract.name):
                spec = yaml.safe_load(contract.read_text())["draft_param_count"]
                self.assertEqual(
                    spec["expected"],
                    derived,
                    f"{contract.name} has drifted from {self.FIXTURE.name}; "
                    "re-run tools/derive-dspark-param-count.py",
                )
                self.assertIn("value", re.compile(spec["pattern"]).groupindex)

    def test_the_fixture_covers_every_stage_the_contracts_assert(self):
        import yaml

        fixture = json.loads(self.FIXTURE.read_text())
        for stage, families in fixture["per_stage_expert_params"].items():
            with self.subTest(stage=stage):
                self.assertGreater(families["routed"], 0)
                self.assertGreater(families["shared"], 0)
        engine = yaml.safe_load(self.CONTRACTS[0].read_text())
        self.assertEqual(
            set(engine["mtp_stages"]), set(fixture["per_stage_expert_params"])
        )


class TestDocumentedPathsExist(EvidenceCase):
    """Docs must not name a contract file that was renamed or never existed."""

    def referenced_names(self, text):
        return set(re.findall(r"[\w./-]*dspark-evidence-[\w.-]+\.yaml", text))

    def test_every_contract_named_in_the_checker_docstring_exists(self):
        text = (PROJECT_DIR / "tools/check-dspark-startup-evidence.py").read_text()
        names = self.referenced_names(text)
        self.assertTrue(names, "the checker docstring names no contract at all")
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(
                    (PROJECT_DIR / "tools" / Path(name).name).is_file(),
                    f"docstring references {name}, which does not exist",
                )

    def test_every_contract_named_in_the_tools_readme_exists(self):
        text = (PROJECT_DIR / "tools/README.md").read_text()
        for name in self.referenced_names(text):
            with self.subTest(name=name):
                self.assertTrue(
                    (PROJECT_DIR / "tools" / Path(name).name).is_file(),
                    f"README references {name}, which does not exist",
                )


if __name__ == "__main__":
    unittest.main()
