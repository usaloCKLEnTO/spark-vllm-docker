#!/usr/bin/env python3
"""Offline tests for tools/check-dspark-startup-evidence.py.

The gate exists because both DSpark failures it looks for are SILENT: the
server starts, answers, and is simply slow. So the tests assert the exit code
rather than the wording -- a pass must be 0 and every missing-or-wrong class
must be non-zero, because that exit code is what a launch procedure keys on.

Run with: python3 -m unittest tests.test_dspark_startup_evidence -v
"""

import json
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


if __name__ == "__main__":
    unittest.main()
