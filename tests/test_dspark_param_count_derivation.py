#!/usr/bin/env python3
"""Offline tests for tools/derive-dspark-param-count.py.

`draft_param_count: 97` is only evidence if it was derived on the path the
runtime actually takes. It was not, for a while: an earlier replay used the
MEGA expert mapping while this deployment runs the FUSED one, and it returned
the right total anyway — the two mappings differ in destination NAMES, not in
counts, so the number alone could never have caught the mistake.

So these tests assert the NAMES, not just the totals, and reproduce the
checked-in fixture mechanically in fused mode. The checkpoint is not available
offline, so the full 4705-name `mtp.*` inventory is regenerated from
`dspark-mtp-name-inventory-0731.json`, which was enumerated from the deployed
snapshot's safetensors headers.

Run with: python3 -m unittest tests.test_dspark_param_count_derivation -v
"""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DERIVE = PROJECT_DIR / "tools/derive-dspark-param-count.py"
COUNT_FIXTURE = json.loads(
    (PROJECT_DIR / "tests/fixtures/dspark-param-count-0731.json").read_text()
)
INVENTORY = json.loads(
    (PROJECT_DIR / "tests/fixtures/dspark-mtp-name-inventory-0731.json").read_text()
)
CONTRACTS = (
    PROJECT_DIR / "tools/dspark-evidence-0731-engine.yaml",
    PROJECT_DIR / "tools/dspark-evidence-0731-worker.yaml",
)


def load_derive():
    spec = importlib.util.spec_from_file_location("derive_dspark", DERIVE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rebuild_names() -> list[str]:
    """The exact `mtp.*` name list the deployed checkpoint carries."""
    names = list(INVENTORY["other_names"])
    for template in INVENTORY["routed_templates"]:
        for expert in range(INVENTORY["num_routed_experts"]):
            names.append(template.replace("<E>", str(expert)))
    for stage in range(3):
        for suffix in INVENTORY["shared_suffixes"]:
            names.append(f"mtp.{stage}.{suffix}")
    return names


class TestInventoryRegeneratesTheCheckpoint(unittest.TestCase):
    def test_the_rebuilt_name_list_matches_the_observed_total(self):
        self.assertEqual(len(rebuild_names()), INVENTORY["total"])
        self.assertEqual(INVENTORY["total"], 4705)

    def test_the_rebuilt_list_has_no_duplicates(self):
        names = rebuild_names()
        self.assertEqual(len(names), len(set(names)))


class TestFusedMappingDestinations(unittest.TestCase):
    """The names are what separate the two mappings; the counts do not."""

    def setUp(self):
        self.derive = load_derive()
        self.names = rebuild_names()

    def fused(self, **kwargs):
        return self.derive.replay(self.names, 256, mapping="fused", **kwargs)[0]

    def mega(self, **kwargs):
        return self.derive.replay(self.names, 256, mapping="mega", **kwargs)[0]

    def test_fused_routed_destinations_carry_the_wrapper_segment(self):
        loaded = self.fused()
        for stage in range(3):
            for shard in ("w13_", "w2_"):
                with self.subTest(stage=stage, shard=shard):
                    self.assertIn(
                        f"model.layers.{stage}.ffn.experts.routed_experts.{shard}weight",
                        loaded,
                    )

    def test_fused_destinations_are_never_the_direct_mega_form(self):
        loaded = self.fused()
        for stage in range(3):
            for shard in ("w13_", "w2_"):
                with self.subTest(stage=stage, shard=shard):
                    self.assertNotIn(
                        f"model.layers.{stage}.ffn.experts.{shard}weight", loaded
                    )

    def test_mega_destinations_are_the_direct_form_and_carry_no_wrapper(self):
        loaded = self.mega()
        for stage in range(3):
            self.assertIn(f"model.layers.{stage}.ffn.experts.w13_weight", loaded)
        self.assertFalse(
            [p for p in loaded if "experts.routed_experts." in p],
            "mega mapping must not produce wrapper-segment destinations",
        )

    def test_the_two_mappings_differ_in_names_while_agreeing_on_count(self):
        """The exact trap: identical totals, different destinations."""
        fused, mega = self.fused(), self.mega()
        self.assertEqual(len(fused), len(mega))
        self.assertNotEqual(fused, mega)

    def test_the_shared_family_is_unchanged_by_the_mapping(self):
        fused, mega = self.fused(), self.mega()
        shared = lambda s: {p for p in s if ".shared_experts." in p}  # noqa: E731
        self.assertEqual(shared(fused), shared(mega))
        for stage in range(3):
            self.assertIn(
                f"model.layers.{stage}.ffn.shared_experts.gate_up_proj.weight", fused
            )
            self.assertIn(
                f"model.layers.{stage}.ffn.shared_experts.down_proj.weight", fused
            )


class TestCheckedInFixtureIsProducedInFusedMode(unittest.TestCase):
    """The committed numbers must be reproducible, in the declared mode."""

    def setUp(self):
        self.derive = load_derive()
        self.names = rebuild_names()

    def test_the_fixture_declares_the_fused_mapping(self):
        self.assertEqual(COUNT_FIXTURE["expert_mapping"], "fused")

    def test_fused_replay_reproduces_the_committed_count_and_skips(self):
        loaded, skipped = self.derive.replay(self.names, 256, mapping="fused")
        self.assertEqual(len(loaded), COUNT_FIXTURE["expected_param_count"])
        self.assertEqual(skipped, COUNT_FIXTURE["silently_skipped_routed_weights"])
        self.assertEqual(skipped, 0)

    def test_fused_replay_reproduces_both_committed_counterfactuals(self):
        no_shared, _ = self.derive.replay(
            self.names, 256, mapping="fused", drop_shared_w1w3=True
        )
        no_routed, _ = self.derive.replay(
            self.names, 256, mapping="fused", drop_routed=True
        )
        self.assertEqual(
            len(no_shared), COUNT_FIXTURE["counterfactual_missing_shared_w1w3"]
        )
        self.assertEqual(
            len(no_routed), COUNT_FIXTURE["counterfactual_missing_routed_mapping"]
        )

    def test_the_committed_counterfactuals_actually_discriminate(self):
        healthy = COUNT_FIXTURE["expected_param_count"]
        self.assertNotEqual(healthy, COUNT_FIXTURE["counterfactual_missing_shared_w1w3"])
        self.assertNotEqual(
            healthy, COUNT_FIXTURE["counterfactual_missing_routed_mapping"]
        )

    def test_both_contracts_pin_the_reproduced_count(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML unavailable; shipped contracts are YAML")
        for contract in CONTRACTS:
            with self.subTest(contract=contract.name):
                spec = yaml.safe_load(contract.read_text())["draft_param_count"]
                self.assertEqual(
                    spec["expected"], COUNT_FIXTURE["expected_param_count"]
                )

    def test_per_stage_expert_params_match_the_fixture(self):
        loaded, _ = self.derive.replay(self.names, 256, mapping="fused")
        for stage, families in COUNT_FIXTURE["per_stage_expert_params"].items():
            index = stage.split(".")[1]
            prefix = f"model.layers.{index}."
            routed = [
                p
                for p in loaded
                if p.startswith(prefix)
                and ".ffn.experts." in p
                and ".shared_experts." not in p
            ]
            shared = [
                p for p in loaded if p.startswith(prefix) and ".shared_experts." in p
            ]
            with self.subTest(stage=stage):
                self.assertEqual(len(routed), families["routed"])
                self.assertEqual(len(shared), families["shared"])


if __name__ == "__main__":
    unittest.main()
