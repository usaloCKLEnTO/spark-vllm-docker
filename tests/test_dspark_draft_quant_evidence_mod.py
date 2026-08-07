#!/usr/bin/env python3
"""Offline tests for mods/dspark-draft-quant-evidence.

Three things have to hold, and none is provable by reading the patcher. Each
was learned from a revision that compiled, imported cleanly, and would still
have failed a real launch:

1. The injected code, driven at the REAL runtime shape, emits lines the shipped
   contracts accept -- no UNKNOWN/ABSENT anywhere. One revision read a
   `self.quant_config` this class does not have; another read the packing
   geometry AFTER `_finalize_moe()` had set those parameters to None. Both
   emitted UNKNOWN, which the contracts forbid.

2. The injected bodies are SELF-CONTAINED. Importing evidence_method.py hands
   the functions that module's globals, so a constant defined beside them
   resolves there and hides a NameError in dspark.py, which receives only the
   bodies. `run_from_patched_target` therefore execs the patched file and
   drives the class it defines.

3. Applying the patch is decided on the COMPLETE post-state, including the
   capture/finalize/report order. A substring marker would call a stale or
   half-applied file "already done" and leave a runtime nobody has verified.

Run with: python3 -m unittest tests.test_dspark_draft_quant_evidence_mod -v
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
MOD_DIR = PROJECT_DIR / "mods/dspark-draft-quant-evidence"
PATCHER = MOD_DIR / "patch_draft_quant_evidence.py"
METHOD_SOURCE = MOD_DIR / "evidence_method.py"
CHECKER = PROJECT_DIR / "tools/check-dspark-startup-evidence.py"
FIXTURE = json.loads(
    (PROJECT_DIR / "tests/fixtures/dspark-draft-config-0731.json").read_text()
)
CONTRACTS = (
    PROJECT_DIR / "tools/dspark-evidence-0731-engine.yaml",
    PROJECT_DIR / "tools/dspark-evidence-0731-worker.yaml",
)

STAGES = 3


# --- driving the injected method at the real runtime shape -------------------


class _Stub:
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


def _named(class_name):
    """An object whose type name is what the runtime would report."""
    return type(class_name, (), {})()


def load_injected_method():
    """Import the EXACT source the patcher injects, with vllm.logger stubbed."""
    captured: list[str] = []

    logger_module = types.ModuleType("vllm.logger")

    def init_logger(_name):
        return _Stub(info=lambda fmt, *args: captured.append(fmt % args))

    logger_module.init_logger = init_logger
    vllm_module = types.ModuleType("vllm")
    vllm_module.logger = logger_module
    sys.modules.setdefault("vllm", vllm_module)
    sys.modules["vllm.logger"] = logger_module

    spec = importlib.util.spec_from_file_location(
        "dspark_evidence_method", METHOD_SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._log_draft_quant_evidence, captured


HIDDEN = 7168


def _mega_moe_experts(
    class_name,
    scale_width=HIDDEN // 32,
    weight_dtype="torch.uint8",
    scale_dtype="torch.uint8",
    scale_kind="block",
    packed_width=HIDDEN // 2,
):
    """The mega-MoE routed experts: no quant_method, MX geometry in params.

    Mirrors DeepseekV4MegaMoEExperts as observed in the instrumented run --
    w13_weight packs two FP4 values per byte, and w13_weight_scale carries one
    E8M0 scale per 32 weights. The knobs exist so tests can bend one dimension
    at a time.
    """
    weight = _Stub(shape=(256, 4096, packed_width), dtype=weight_dtype)
    scale = _Stub(shape=(256, 4096, scale_width), dtype=scale_dtype,
                  quant_method=scale_kind)
    module = type(class_name, (), {})()
    module.w13_weight = weight
    module.w13_weight_scale = scale
    return module


def build_model(routed="DeepseekV4MegaMoEExperts", shared="Fp8LinearMethod",
                stages=STAGES, routed_has_quant_method=False,
                bend_stage=None, **geometry):
    """A stand-in shaped like DSparkDeepseekV4ForCausalLM's real attributes.

    `bend_stage` applies `geometry` to that stage only, so a test can prove a
    later stage is judged on its own evidence.
    """
    layers = []
    for stage in range(stages):
        stage_geometry = geometry if (bend_stage is None or bend_stage == stage) else {}
        if not routed:
            experts = None
        elif routed_has_quant_method:
            experts = _Stub(quant_method=_named(routed))
        else:
            experts = _mega_moe_experts(routed, **stage_geometry)
        ffn = _Stub(
            experts=experts,
            shared_experts=(
                _Stub(quant_method=_named(shared)) if shared else None
            ),
        )
        layers.append(_Stub(ffn=ffn))
    return _Stub(
        draft_model_config=_Stub(**FIXTURE["draft_model_config"]),
        config=_Stub(**FIXTURE["hf_config"]),
        model=_Stub(layers=layers),
    )


def load_injected_pair():
    """Both injected functions, sharing one captured-log list."""
    report, captured = load_injected_method()
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dspark_evidence_method", METHOD_SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._capture_draft_quant_evidence, report, captured


def finalize(model):
    """What DeepseekV4MegaMoEExperts.finalize_weights() really does.

    It transforms the loader-side parameters into MegaMoE views and then drops
    them -- `self.w13_weight = None; self.w13_weight_scale = None`. Anything
    reading geometry after this point sees nothing, which is the whole reason
    the capture pass exists.
    """
    for layer in model.layers:
        experts = getattr(getattr(layer, "ffn", None), "experts", None)
        if experts is not None and hasattr(experts, "w13_weight"):
            experts.w13_weight = None
            experts.w13_weight_scale = None


def emit(skip_capture=False, skip_finalize=False, **kwargs) -> list[str]:
    """Drive capture -> finalize -> report, the order the patcher enforces."""
    capture, report, captured = load_injected_pair()
    model = build_model(**kwargs)
    if not skip_capture:
        capture(model)
    if not skip_finalize:
        finalize(model.model)
    report(model)
    return captured


def run_checker(log_text, contract):
    return subprocess.run(
        [sys.executable, str(CHECKER), "--contract", str(contract)],
        input=log_text,
        capture_output=True,
        text=True,
    )


# The non-DSpark lines a real startup carries, so the contracts' other clauses
# are satisfied and these tests isolate the instrumentation's own output.
ENGINE_CONTEXT = [
    "INFO [config.py:775] Detected quantization_config.scale_fmt=ue8m0; "
    "enabling UE8M0 for DeepGEMM.",
    "INFO [core.py:116] config: speculative_config=SpeculativeConfig("
    "method='dspark', num_spec_tokens=5), quantization=deepseek_v4_fp8",
    "(Worker_TP0) INFO [quant_config.py:75] DeepSeek V4 expert_dtype resolved to 'fp4'",
    "(Worker_TP0) INFO [mxfp4.py:1834] Using B12xExperts",
    "(Worker_TP0) WARNING [b12x_moe.py:810] B12X MoE force-A8 enabled: using "
    "quant_mode=w4a8_mx for E8M0 FP4 weights.",
    "(Worker_TP0) INFO [dspark.py:542] DSpark draft model loaded: 97 params",
    "(Worker_TP0) INFO [speculator.py:188] Capturing model for DSpark speculator...",
]


def full_log(evidence_lines, context=None):
    return "\n".join((context or ENGINE_CONTEXT) + list(evidence_lines)) + "\n"


def run_from_patched_target(**kwargs):
    """Execute the methods from the PATCHED FILE's own namespace.

    Importing evidence_method.py gives the functions that module's globals, so
    anything they reference from beside them resolves and the test passes --
    while the real dspark.py, which receives ONLY the function bodies, raises
    NameError. That is exactly how an `EVIDENCE_ATTR` module constant reached a
    launch-blocking state: it compiled, and it imported cleanly.

    So: patch a stub, exec the patched source in a fresh namespace, and drive
    the class it defines. Any global the methods need and do not carry blows up
    here.
    """
    import tempfile

    root = Path(tempfile.mkdtemp()) / "deepseek_v4"
    (root / "nvidia").mkdir(parents=True)
    target = root / "nvidia" / "dspark.py"
    target.write_text(PRISTINE_STUB)
    result = subprocess.run(
        [sys.executable, str(PATCHER), str(root)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr

    captured: list[str] = []
    logger_module = types.ModuleType("vllm.logger")
    logger_module.init_logger = lambda _n: _Stub(
        info=lambda fmt, *args: captured.append(fmt % args)
    )
    vllm_module = types.ModuleType("vllm")
    vllm_module.logger = logger_module
    sys.modules.setdefault("vllm", vllm_module)
    sys.modules["vllm.logger"] = logger_module

    namespace: dict = {"__name__": "patched_dspark"}
    exec(compile(target.read_text(), str(target), "exec"), namespace)
    cls = namespace["DSparkDeepseekV4ForCausalLM"]

    model = build_model(**kwargs)
    instance = object.__new__(cls)
    instance.draft_model_config = model.draft_model_config
    instance.config = model.config
    instance.model = model.model

    instance._capture_draft_quant_evidence()
    finalize(model.model)
    instance._log_draft_quant_evidence()
    return captured


class TestInjectedMethodsAreSelfContained(unittest.TestCase):
    """The injected bodies must need nothing that is not injected with them."""

    def test_they_run_in_the_patched_targets_own_namespace(self):
        lines = run_from_patched_target()
        self.assertEqual(len(lines), STAGES * 2)
        for line in lines:
            self.assertNotIn("UNKNOWN", line)
            self.assertNotIn("ABSENT", line)

    def test_the_patched_target_defines_every_global_they_reference(self):
        """A NameError here means a constant was left behind in the mod file."""
        import tempfile

        root = Path(tempfile.mkdtemp()) / "deepseek_v4"
        (root / "nvidia").mkdir(parents=True)
        target = root / "nvidia" / "dspark.py"
        target.write_text(PRISTINE_STUB)
        subprocess.run(
            [sys.executable, str(PATCHER), str(root)], capture_output=True, text=True
        )
        patched = target.read_text()
        beside = [
            line.split("=")[0].strip()
            for line in METHOD_SOURCE.read_text().splitlines()
            if line and not line.startswith((" ", "\t", "#", "def ", "from ", "import "))
            and "=" in line and not line.startswith('"')
        ]
        for name in beside:
            with self.subTest(name=name):
                self.assertNotIn(
                    name,
                    patched,
                    f"{name} is defined beside the methods but referenced inside "
                    "them; it will be an undefined global in dspark.py",
                )

    def test_the_emitted_lines_pass_both_contracts_end_to_end(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML unavailable; shipped contracts are YAML")
        lines = run_from_patched_target()
        for contract in CONTRACTS:
            with self.subTest(contract=contract.name):
                context = (
                    ENGINE_CONTEXT
                    if "engine" in contract.name
                    else [c for c in ENGINE_CONTEXT if "speculative_config" not in c]
                )
                result = run_checker(full_log(lines, context), contract)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class TestInstrumentationOutput(unittest.TestCase):
    """What the mod actually prints, at the real 0731 shape."""

    def test_it_resolves_every_field_and_never_reports_unknown(self):
        lines = emit()
        self.assertEqual(len(lines), STAGES * 2)
        joined = "\n".join(lines)
        self.assertNotIn("UNKNOWN", joined)
        self.assertNotIn("ABSENT", joined)

    def test_it_reports_both_families_for_every_stage(self):
        lines = emit()
        for stage in range(STAGES):
            for family in ("routed_experts", "shared_experts"):
                with self.subTest(stage=stage, family=family):
                    self.assertTrue(
                        any(
                            f"mtp.{stage} {family} quantization:" in line
                            for line in lines
                        ),
                        f"no line for mtp.{stage} {family}",
                    )

    def test_it_reports_the_native_methods_and_the_draft_config(self):
        routed = [line for line in emit() if "routed_experts" in line][0]
        self.assertIn(
            f"method={FIXTURE['expected_quant_method']['routed']}", routed
        )
        self.assertIn(
            f"draft_quantization={FIXTURE['draft_model_config']['quantization']}",
            routed,
        )
        self.assertIn(f"expert_dtype={FIXTURE['hf_config']['expert_dtype']}", routed)
        # The checkpoint sets no moe_quant_algo; empty is what selects the
        # native path, and it must read as a value rather than a parse failure.
        self.assertIn("moe_quant_algo=<none>", routed)

    def test_a_missing_quant_config_attribute_reports_unknown_not_a_guess(self):
        """The regression: reading an attribute this class does not have."""
        method, captured = load_injected_method()
        model = build_model()
        del model.draft_model_config
        method(model)
        self.assertTrue(any("draft_quantization=UNKNOWN" in c for c in captured))


class TestInstrumentationSatisfiesTheShippedContracts(unittest.TestCase):
    """End-to-end: the emitted lines are what the contracts actually require."""

    def setUp(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML unavailable; shipped contracts are YAML")

    def test_engine_contract_passes_on_an_instrumented_log(self):
        result = run_checker(full_log(emit()), CONTRACTS[0])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_worker_contract_passes_on_an_instrumented_log(self):
        context = [
            line for line in ENGINE_CONTEXT if "speculative_config" not in line
        ]
        result = run_checker(full_log(emit(), context), CONTRACTS[1])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_the_same_log_without_the_instrumentation_is_refused(self):
        for contract in CONTRACTS:
            with self.subTest(contract=contract.name):
                result = run_checker(full_log([]), contract)
                self.assertEqual(result.returncode, 1)
                self.assertIn("draft_quantization", result.stdout + result.stderr)

    def test_an_nvfp4_draft_method_is_refused(self):
        """The defect this whole gate exists for, seen through the mod."""
        result = run_checker(
            full_log(emit(routed="ModelOptNvFp4FusedMoE")), CONTRACTS[0]
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("draft_quantization", result.stdout + result.stderr)

    def test_an_unresolved_field_is_refused(self):
        method, captured = load_injected_method()
        model = build_model()
        del model.config
        method(model)
        result = run_checker(full_log(captured), CONTRACTS[0])
        self.assertEqual(result.returncode, 1)
        self.assertIn("unresolved_draft_evidence", result.stdout + result.stderr)

    def test_a_stage_that_names_a_family_but_reports_no_method_is_refused(self):
        """The family word alone must not stand in for a resolved method.

        `expert_families` is satisfied by any line mentioning the stage and the
        family, so without the per-stage method check a log could report one
        stage properly and merely NAME the rest.
        """
        lines = [line for line in emit() if line.startswith("DSpark draft stage mtp.0")]
        for stage in (1, 2):
            for family in ("routed", "shared"):
                lines.append(
                    f"DSpark draft stage mtp.{stage} {family}_experts "
                    "(no quantization reported)"
                )
        for contract in CONTRACTS:
            with self.subTest(contract=contract.name):
                result = run_checker(full_log(lines), contract)
                self.assertEqual(result.returncode, 1)
                out = result.stdout + result.stderr
                for stage in (1, 2):
                    for family in ("routed", "shared"):
                        self.assertIn(f"mtp.{stage}:{family}_method", out)

    def test_a_missing_method_on_a_single_stage_family_is_refused(self):
        for stage in range(STAGES):
            for family in ("routed", "shared"):
                with self.subTest(stage=stage, family=family):
                    drop = f"DSpark draft stage mtp.{stage} {family}_experts"
                    lines = [ln for ln in emit() if not ln.startswith(drop)]
                    result = run_checker(full_log(lines), CONTRACTS[0])
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(
                        f"mtp.{stage}:{family}_method",
                        result.stdout + result.stderr,
                    )

    def test_a_wrong_routed_method_on_a_LATER_stage_is_refused(self):
        """mtp.0 being native must not cover for mtp.2 inheriting NVFP4."""
        for stage in range(STAGES):
            with self.subTest(stage=stage):
                lines = []
                for line in emit():
                    if line.startswith(
                        f"DSpark draft stage mtp.{stage} routed_experts"
                    ):
                        line = line.replace(
                            f"method={FIXTURE['expected_quant_method']['routed']}",
                            "method=ModelOptNvFp4FusedMoE",
                        )
                    lines.append(line)
                result = run_checker(full_log(lines), CONTRACTS[0])
                self.assertEqual(result.returncode, 1)
                self.assertIn(
                    f"mtp.{stage}:routed_method", result.stdout + result.stderr
                )

    def test_an_unresolved_method_on_a_single_stage_is_refused(self):
        for placeholder in ("UNKNOWN", "ABSENT"):
            with self.subTest(placeholder=placeholder):
                lines = []
                for line in emit():
                    if line.startswith("DSpark draft stage mtp.1 shared_experts"):
                        line = line.replace(
                            "method=Fp8LinearMethod", f"method={placeholder}"
                        )
                    lines.append(line)
                result = run_checker(full_log(lines), CONTRACTS[0])
                self.assertEqual(result.returncode, 1)
                self.assertIn(
                    "mtp.1:shared_method", result.stdout + result.stderr
                )

    def test_the_emitted_geometry_matches_the_fixture(self):
        """The contract's field patterns and the fixture describe one reality."""
        expected = FIXTURE["expected_routed_packing"]
        routed = [line for line in emit() if "routed_experts" in line][0]
        for key in ("scale_kind", "scale_block", "weight_dtype", "scale_dtype"):
            with self.subTest(field=key):
                self.assertIn(f"{key}={expected[key]}", routed)

    def test_a_non_divisible_scale_width_cannot_masquerade_as_block_32(self):
        """Floor division turned a nonsense width of 223 into a tidy 32."""
        lines = emit(scale_width=223)
        routed = [line for line in lines if "routed_experts" in line][0]
        self.assertNotIn("scale_block=32", routed)
        self.assertIn("scale_block=UNKNOWN", routed)
        for contract in CONTRACTS:
            with self.subTest(contract=contract.name):
                result = run_checker(full_log(lines), contract)
                self.assertEqual(result.returncode, 1)

    def test_a_zero_or_negative_dimension_is_unresolved(self):
        for width in (0, -1):
            with self.subTest(scale_width=width):
                routed = [ln for ln in emit(scale_width=width) if "routed_experts" in ln][0]
                self.assertIn("scale_block=UNKNOWN", routed)

    def test_a_real_but_wrong_block_size_is_refused(self):
        """16 is NVFP4's block size, and it divides exactly — a real number."""
        for block in (16, 64):
            with self.subTest(block=block):
                lines = emit(scale_width=HIDDEN // block)
                routed = [ln for ln in lines if "routed_experts" in ln][0]
                self.assertIn(f"scale_block={block}", routed)
                result = run_checker(full_log(lines), CONTRACTS[0])
                self.assertEqual(result.returncode, 1, f"block {block} accepted")

    def test_a_literal_320_or_321_block_is_refused_by_the_contract(self):
        for bogus in ("320", "321"):
            with self.subTest(block=bogus):
                lines = [
                    line.replace("scale_block=32 ", f"scale_block={bogus} ")
                    for line in emit()
                ]
                result = run_checker(full_log(lines), CONTRACTS[0])
                self.assertEqual(result.returncode, 1)
                self.assertIn("mtp.0:routed_method", result.stdout + result.stderr)

    def test_geometry_is_required_on_every_stage_not_just_the_first(self):
        """mtp.0 being correct must not vouch for mtp.1 or mtp.2."""
        for stage in range(STAGES):
            with self.subTest(bent_stage=stage):
                # block 17: divides exactly, so it is a real number, just wrong.
                lines = emit(bend_stage=stage, scale_width=(HIDDEN // 17))
                result = run_checker(full_log(lines), CONTRACTS[0])
                self.assertEqual(result.returncode, 1)
                self.assertIn(
                    f"mtp.{stage}:routed_method", result.stdout + result.stderr
                )

    def test_a_wrong_scale_kind_or_dtype_on_any_stage_is_refused(self):
        bends = {
            "scale_kind": {"scale_kind": "tensor"},
            "weight_dtype": {"weight_dtype": "torch.int8"},
            "scale_dtype": {"scale_dtype": "torch.float8_e4m3fn"},
        }
        for field, geometry in bends.items():
            for stage in range(STAGES):
                with self.subTest(field=field, stage=stage):
                    lines = emit(bend_stage=stage, **geometry)
                    result = run_checker(full_log(lines), CONTRACTS[0])
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(
                        f"mtp.{stage}:routed_method", result.stdout + result.stderr
                    )

    def test_a_quant_method_backed_module_without_geometry_is_refused(self):
        """The contract must not advertise a native form that cannot pass.

        `Mxfp4MoEMethod` is deliberately absent from native_draft_quant: such a
        module has no w13_* parameters, so it could never satisfy the geometry
        the routed family requires.
        """
        lines = emit(routed="Mxfp4MoEMethod", routed_has_quant_method=True)
        routed = [line for line in lines if "routed_experts" in line][0]
        self.assertIn("method=Mxfp4MoEMethod", routed)
        self.assertIn("scale_block=UNKNOWN", routed)
        for contract in CONTRACTS:
            with self.subTest(contract=contract.name):
                import yaml

                native = yaml.safe_load(contract.read_text())["native_draft_quant"]
                self.assertNotIn(
                    "Mxfp4MoEMethod",
                    native,
                    "contract advertises a native value that cannot satisfy its "
                    "own geometry requirements",
                )
                result = run_checker(full_log(lines), contract)
                self.assertEqual(result.returncode, 1)

    def test_the_geometry_survives_finalization_dropping_the_parameters(self):
        """The blocker this two-phase design exists for.

        `finalize_weights()` sets `w13_weight`/`w13_weight_scale` to None. A
        reporter that read them after `_finalize_moe()` — as an earlier
        revision did — emits UNKNOWN on every stage and the gate refuses the
        run. Every `emit()` here already finalizes; this pins the behaviour
        explicitly.
        """
        lines = emit()  # capture -> finalize (drops params) -> report
        for line in lines:
            self.assertNotIn("UNKNOWN", line)
        routed = [line for line in lines if "routed_experts" in line][0]
        self.assertIn("scale_block=32", routed)
        for contract in CONTRACTS:
            with self.subTest(contract=contract.name):
                result = run_checker(full_log(lines), contract)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_reading_after_finalization_without_a_capture_is_unresolved(self):
        """Proof the capture is what saves it, not luck."""
        lines = emit(skip_capture=True)
        routed = [line for line in lines if "routed_experts" in line][0]
        self.assertIn("scale_block=UNKNOWN", routed)
        result = run_checker(full_log(lines), CONTRACTS[0])
        self.assertEqual(result.returncode, 1)

    def test_a_punctuation_suffix_on_any_native_field_is_refused(self):
        """`(?![\\w.])` let `32-evil` through — `-` is not a word character."""
        fields = {
            "scale_kind": "scale_kind=block",
            "scale_block": "scale_block=32",
            "weight_dtype": "weight_dtype=torch.uint8",
            "scale_dtype": "scale_dtype=torch.uint8",
        }
        for field, token in fields.items():
            for suffix in ("-evil", "-16", ":evil", ",evil", "/evil"):
                with self.subTest(field=field, suffix=suffix):
                    lines = [
                        line.replace(f"{token} ", f"{token}{suffix} ")
                        for line in emit()
                    ]
                    self.assertTrue(
                        any(f"{token}{suffix}" in line for line in lines),
                        "the suffix was not actually applied",
                    )
                    result = run_checker(full_log(lines), CONTRACTS[0])
                    self.assertEqual(
                        result.returncode,
                        1,
                        f"{token}{suffix} accepted as {token}",
                    )

    def test_a_prefixed_native_field_is_refused(self):
        """The left edge matters too: `evil-scale_block=32` is not our field."""
        lines = [
            line.replace(" scale_block=32", " evil-scale_block=32")
            for line in emit()
        ]
        result = run_checker(full_log(lines), CONTRACTS[0])
        self.assertEqual(result.returncode, 1)

    def test_a_missing_shared_family_on_one_stage_is_refused(self):
        lines = [
            line
            for line in emit()
            if not (line.startswith("DSpark draft stage mtp.2 shared_experts"))
        ]
        result = run_checker(full_log(lines), CONTRACTS[0])
        self.assertEqual(result.returncode, 1)
        self.assertIn("mtp.2:shared_experts", result.stdout + result.stderr)


# --- P2: idempotence decided on the complete post-state ----------------------


class TestPatcherPostState(unittest.TestCase):
    """A substring marker would call a half-applied file done."""

    def setUp(self):
        import tempfile

        self.root = Path(tempfile.mkdtemp()) / "deepseek_v4"
        (self.root / "nvidia").mkdir(parents=True)
        self.target = self.root / "nvidia" / "dspark.py"
        self.target.write_text(PRISTINE_STUB)

    def run_patcher(self, *args):
        return subprocess.run(
            [sys.executable, str(PATCHER), str(self.root), *args],
            capture_output=True,
            text=True,
        )

    def test_clean_then_apply_then_idempotent(self):
        self.assertIn("CLEAN", self.run_patcher("--check").stdout)
        self.assertEqual(self.run_patcher().returncode, 0)
        self.assertIn("PATCHED", self.run_patcher("--check").stdout)
        again = self.run_patcher()
        self.assertEqual(again.returncode, 0)
        self.assertIn("already applied", again.stdout)

    def test_the_result_compiles_and_calls_before_the_summary_line(self):
        self.run_patcher()
        text = self.target.read_text()
        compile(text, "patched", "exec")
        self.assertLess(
            text.index("self._log_draft_quant_evidence()"),
            text.index("DSpark draft model loaded"),
        )

    def test_a_call_without_the_method_is_PARTIAL_and_refused(self):
        self.target.write_text(
            PRISTINE_STUB.replace(
                "        self._finalize_moe()\n",
                "        self._finalize_moe()\n        self._log_draft_quant_evidence()\n",
            )
        )
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)
        apply_result = self.run_patcher()
        self.assertEqual(apply_result.returncode, 1)
        self.assertIn("partially or differently instrumented", apply_result.stderr)

    def test_a_stale_method_variant_is_PARTIAL_not_already_applied(self):
        """The exact failure a substring marker hides."""
        self.run_patcher()
        stale = self.target.read_text().replace(
            "moe_quant_algo=%s", "moe_quant_algo=STALE%s", 1
        )
        self.target.write_text(stale)
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_the_name_in_a_comment_alone_is_not_applied(self):
        self.target.write_text(
            "# _log_draft_quant_evidence is not applied here\n" + PRISTINE_STUB
        )
        self.assertEqual(self.run_patcher("--check").returncode, 1)

    def test_a_duplicated_call_is_PARTIAL(self):
        self.run_patcher()
        text = self.target.read_text().replace(
            "        self._log_draft_quant_evidence()\n",
            "        self._log_draft_quant_evidence()\n"
            "        self._log_draft_quant_evidence()\n",
            1,
        )
        self.target.write_text(text)
        self.assertIn("PARTIAL", self.run_patcher("--check").stdout)

    def test_an_ambiguous_anchor_is_refused(self):
        self.target.write_text(
            PRISTINE_STUB.replace(
                "        self._finalize_moe()\n",
                "        self._finalize_moe()\n        self._finalize_moe()\n",
            )
        )
        result = self.run_patcher()
        self.assertEqual(result.returncode, 1)
        self.assertIn("refusing to guess", result.stderr)

    def test_a_missing_anchor_is_refused_not_force_applied(self):
        self.target.write_text(PRISTINE_STUB.replace("        self._finalize_moe()\n", ""))
        result = self.run_patcher()
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.target.read_text().count("_log_draft_quant_evidence"), 0)

    def test_content_appended_to_the_method_body_is_PARTIAL(self):
        """A substring test passes "the exact method, plus anything else"."""
        self.run_patcher()
        text = self.target.read_text()
        marker = '            "DSpark draft stage mtp.%d shared_experts quantization: method=%s",\n'
        self.assertIn(marker, text)
        self.target.write_text(
            text.replace(
                marker,
                marker + '            # grafted on after the exact method text\n',
                1,
            )
        )
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_a_trailing_duplicate_of_the_method_is_PARTIAL(self):
        """The exact method IS present -- and so is a stale second copy."""
        self.run_patcher()
        text = self.target.read_text()
        start = text.index("    def _log_draft_quant_evidence(self) -> None:")
        end = text.index("\n    def _finalize_moe(self)", start)
        duplicate = text[start:end]
        self.target.write_text(text + "\n\nclass _Stale:\n" + duplicate)
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_an_extra_call_site_outside_load_weights_is_PARTIAL(self):
        self.run_patcher()
        text = self.target.read_text()
        self.target.write_text(
            text.replace(
                "    def _finalize_moe(self) -> None:\n",
                "    def _finalize_moe(self) -> None:\n"
                "        self._log_draft_quant_evidence()\n",
                1,
            )
        )
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_the_method_moved_out_of_the_instrumented_class_is_PARTIAL(self):
        self.run_patcher()
        text = self.target.read_text()
        start = text.index("    def _log_draft_quant_evidence(self) -> None:")
        end = text.index("\n    def _finalize_moe(self)", start)
        moved = text[:start] + text[end:] + "\n\nclass _Elsewhere:\n" + text[start:end]
        self.target.write_text(moved)
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_the_report_moved_before_finalize_moe_is_PARTIAL(self):
        """Placement is contractual: reporting before _finalize_moe() would
        describe layers that had not finalized, so it must not read as applied."""
        self.run_patcher()
        text = self.target.read_text()
        moved = text.replace(
            "        self._finalize_moe()\n        self._log_draft_quant_evidence()\n",
            "        self._log_draft_quant_evidence()\n        self._finalize_moe()\n",
            1,
        )
        self.assertNotEqual(moved, text)
        self.target.write_text(moved)
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_the_capture_moved_after_finalize_moe_is_PARTIAL(self):
        """The capture MUST precede finalization -- it drops what the capture
        reads, so a capture after it would snapshot nothing."""
        self.run_patcher()
        text = self.target.read_text()
        moved = text.replace(
            "        self._capture_draft_quant_evidence()\n        self._finalize_moe()\n",
            "        self._finalize_moe()\n        self._capture_draft_quant_evidence()\n",
            1,
        )
        self.assertNotEqual(moved, text)
        self.target.write_text(moved)
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)
        self.assertIn("immediately before", check.stderr)

    def test_a_missing_capture_call_is_PARTIAL(self):
        self.run_patcher()
        text = self.target.read_text()
        self.target.write_text(
            text.replace("        self._capture_draft_quant_evidence()\n", "", 1)
        )
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_another_objects_finalize_moe_does_not_satisfy_adjacency(self):
        """`other._finalize_moe()` must not stand in for `self._finalize_moe()`.

        Matching the attribute alone would let a foreign call satisfy the
        adjacency rule while the REAL finalization still ran afterwards -- so
        the report would describe half-built layers and still read as applied.
        """
        self.run_patcher()
        text = self.target.read_text()
        spoofed = text.replace(
            "        self._finalize_moe()\n        self._log_draft_quant_evidence()\n",
            "        other._finalize_moe()\n"
            "        self._log_draft_quant_evidence()\n"
            "        self._finalize_moe()\n",
            1,
        )
        self.assertNotEqual(spoofed, text)
        self.target.write_text(spoofed)
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)
        self.assertIn("immediately", check.stderr)

    def test_the_report_call_on_another_object_is_not_counted_as_ours(self):
        self.run_patcher()
        text = self.target.read_text()
        self.target.write_text(
            text.replace(
                "        self._log_draft_quant_evidence()\n",
                "        other._log_draft_quant_evidence()\n",
                1,
            )
        )
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_the_call_moved_after_the_summary_is_PARTIAL(self):
        self.run_patcher()
        text = self.target.read_text()
        moved = text.replace("        self._log_draft_quant_evidence()\n", "", 1)
        moved = moved.replace(
            "        return loaded_params\n",
            "        self._log_draft_quant_evidence()\n        return loaded_params\n",
            1,
        )
        self.target.write_text(moved)
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_the_call_nested_in_a_conditional_is_PARTIAL(self):
        self.run_patcher()
        text = self.target.read_text()
        nested = text.replace(
            "        self._log_draft_quant_evidence()\n",
            "        if loaded_params:\n            self._log_draft_quant_evidence()\n",
            1,
        )
        self.target.write_text(nested)
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_a_decorator_on_either_injected_method_is_PARTIAL(self):
        """`ast.get_source_segment` starts at `def`, so decorators sit outside
        the compared slice: @staticmethod leaves the body byte-identical while
        breaking every `self.<name>()` call site."""
        for name in ("_capture_draft_quant_evidence", "_log_draft_quant_evidence"):
            for decorator in ("@staticmethod", "@classmethod", "@property"):
                with self.subTest(method=name, decorator=decorator):
                    self.target.write_text(PRISTINE_STUB)
                    self.run_patcher()
                    text = self.target.read_text()
                    self.target.write_text(
                        text.replace(
                            f"    def {name}(self) -> None:",
                            f"    {decorator}\n    def {name}(self) -> None:",
                            1,
                        )
                    )
                    check = self.run_patcher("--check")
                    self.assertEqual(check.returncode, 1)
                    self.assertIn("PARTIAL", check.stdout)
                    self.assertIn("decorator", check.stderr)

    def test_a_second_finalize_moe_after_the_report_is_PARTIAL(self):
        """The bracket only means something around ONE finalization."""
        self.run_patcher()
        text = self.target.read_text()
        self.target.write_text(
            text.replace(
                "        self._log_draft_quant_evidence()\n",
                "        self._log_draft_quant_evidence()\n"
                "        self._finalize_moe()\n",
                1,
            )
        )
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)
        self.assertIn("2 times", check.stderr)

    def test_a_NESTED_second_finalize_moe_is_PARTIAL(self):
        """Counting only the direct body statements misses this one.

        A `self._finalize_moe()` inside an `if` leaves the direct-statement
        count at one, so adjacency still holds around the first call — while
        the run finalizes a second time, after the geometry was already read.
        """
        cases = {
            "after the report": (
                "        self._log_draft_quant_evidence()\n",
                "        self._log_draft_quant_evidence()\n"
                "        if loaded_params:\n            self._finalize_moe()\n",
            ),
            "before the capture": (
                "        self._capture_draft_quant_evidence()\n",
                "        if loaded_params:\n            self._finalize_moe()\n"
                "        self._capture_draft_quant_evidence()\n",
            ),
        }
        for where, (old, new) in cases.items():
            with self.subTest(nested=where):
                self.target.write_text(PRISTINE_STUB)
                self.run_patcher()
                self.target.write_text(self.target.read_text().replace(old, new, 1))
                check = self.run_patcher("--check")
                self.assertEqual(check.returncode, 1)
                self.assertIn("PARTIAL", check.stdout)
                self.assertIn("2 times anywhere", check.stderr)

    def test_a_solely_nested_finalize_moe_leaves_nothing_to_bracket(self):
        self.run_patcher()
        self.target.write_text(
            self.target.read_text().replace(
                "        self._finalize_moe()\n",
                "        if loaded_params:\n            self._finalize_moe()\n",
                1,
            )
        )
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)
        self.assertIn("nested", check.stderr)

    def test_a_second_finalize_moe_before_the_capture_is_PARTIAL(self):
        self.run_patcher()
        text = self.target.read_text()
        self.target.write_text(
            text.replace(
                "        self._capture_draft_quant_evidence()\n",
                "        self._finalize_moe()\n"
                "        self._capture_draft_quant_evidence()\n",
                1,
            )
        )
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_an_unparseable_file_is_PARTIAL_not_patched(self):
        self.run_patcher()
        self.target.write_text(self.target.read_text() + "\ndef broken(:\n")
        check = self.run_patcher("--check")
        self.assertEqual(check.returncode, 1)
        self.assertIn("PARTIAL", check.stdout)

    def test_a_refused_apply_leaves_the_file_byte_identical(self):
        original = PRISTINE_STUB.replace("        self._finalize_moe()\n", "")
        self.target.write_text(original)
        self.run_patcher()
        self.assertEqual(self.target.read_text(), original)
        # and no temp files were left behind
        self.assertEqual(
            [p.name for p in self.target.parent.iterdir()], [self.target.name]
        )


# Minimal file carrying the exact structural anchors the patcher targets, in
# the order the reviewed runtime has them.
PRISTINE_STUB = '''"""stub"""


class DSparkDeepseekV4ForCausalLM:
    def load_weights(self, weights):
        loaded_params = set()
        self._finalize_moe()
        self.model.finalize_mhc_weights()
        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params

    def _finalize_moe(self) -> None:
        for layer in self.model.layers:
            layer.ffn.finalize_mega_moe_weights()
'''


if __name__ == "__main__":
    unittest.main()
