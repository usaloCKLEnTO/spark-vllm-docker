#!/usr/bin/env python3
"""Make the DSpark draft state its own resolved quantization, per stage.

The 0731 runtime resolves the draft's expert quantization but never says so.
`DeepseekV4FP8Config.get_quant_method` picks `Mxfp4MoEMethod` or
`ModelOptNvFp4FusedMoE` per layer and logs nothing, and every nearby message is
`logger.info_once`, so the target's identical lines suppress the draft's. The
result is a log in which the draft's path is simply absent -- unprovable either
way, which is exactly the state the evidence gate must refuse.

This mod adds ONE read-only reporting pass at the end of the draft's own
`load_weights`, where the model being described is unambiguously the draft. For
each `mtp.{i}` stage it prints the resolved quantization method of the routed
and shared expert families:

    DSpark draft stage mtp.0 routed_experts quantization: method=Mxfp4MoEMethod
        expert_dtype=fp4 moe_quant_algo= is_scale_e8m0=True
    DSpark draft stage mtp.0 shared_experts quantization: method=Fp8LinearMethod

It reads already-constructed attributes and formats strings. It selects no
kernel, changes no dtype, and moves no weight -- DSpark behaviour is identical
with and without it. Anything it cannot resolve is reported as `UNKNOWN`, never
guessed, so the gate fails closed rather than accepting a hopeful line.

Usage:
    patch_draft_quant_evidence.py --check <vllm-models-deepseek_v4-dir>
    patch_draft_quant_evidence.py <vllm-models-deepseek_v4-dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PREFIX = "[dspark-draft-quant-evidence]"
MARKER = "_log_draft_quant_evidence"
ANCHOR = "        self._finalize_moe()\n"

# Inserted verbatim into the DSpark model class. Every lookup is defensive: a
# missing attribute yields UNKNOWN, which the evidence gate refuses.
METHOD = '''
    def _log_draft_quant_evidence(self) -> None:
        """Report THIS model's resolved expert quantization, per mtp stage.

        Read-only. The draft resolves its quantization silently and every
        nearby message is `info_once`, so the target's identical lines suppress
        the draft's; without this the draft's path is absent from the log.
        """
        from vllm.logger import init_logger

        evidence_logger = init_logger("vllm.models.deepseek_v4.dspark_evidence")

        def method_name(module) -> str:
            if module is None:
                return "ABSENT"
            quant_method = getattr(module, "quant_method", None)
            if quant_method is None:
                return "UNKNOWN"
            return type(quant_method).__name__

        quant_config = getattr(self, "quant_config", None)
        try:
            expert_dtype = getattr(quant_config, "expert_dtype", "UNKNOWN")
        except Exception:
            expert_dtype = "UNKNOWN"
        try:
            moe_quant_algo = getattr(quant_config, "moe_quant_algo", "UNKNOWN")
        except Exception:
            moe_quant_algo = "UNKNOWN"
        try:
            is_scale_e8m0 = getattr(quant_config, "is_scale_e8m0", "UNKNOWN")
        except Exception:
            is_scale_e8m0 = "UNKNOWN"

        for stage, layer in enumerate(self.model.layers):
            ffn = getattr(layer, "ffn", None)
            routed = getattr(ffn, "experts", None) if ffn is not None else None
            shared = getattr(ffn, "shared_experts", None) if ffn is not None else None
            evidence_logger.info(
                "DSpark draft stage mtp.%d routed_experts quantization: "
                "method=%s expert_dtype=%s moe_quant_algo=%s is_scale_e8m0=%s",
                stage,
                method_name(routed),
                expert_dtype,
                moe_quant_algo,
                is_scale_e8m0,
            )
            shared_method = method_name(shared)
            if shared_method in ("UNKNOWN", "ABSENT"):
                shared_proj = (
                    getattr(shared, "down_proj", None) if shared is not None else None
                )
                if shared_proj is not None:
                    shared_method = method_name(shared_proj)
            evidence_logger.info(
                "DSpark draft stage mtp.%d shared_experts quantization: method=%s",
                stage,
                shared_method,
            )
'''


def target_file(root: Path) -> Path:
    path = root / "nvidia" / "dspark.py"
    if not path.is_file():
        raise SystemExit(f"{PREFIX} not found: {path}")
    return path


def is_patched(text: str) -> bool:
    return MARKER in text


def apply(text: str) -> str:
    if ANCHOR not in text:
        raise SystemExit(
            f"{PREFIX} anchor {ANCHOR.strip()!r} not found; the runtime moved and "
            "this mod must be re-derived rather than force-applied"
        )
    if text.count(ANCHOR) != 1:
        raise SystemExit(
            f"{PREFIX} anchor {ANCHOR.strip()!r} appears {text.count(ANCHOR)} times; "
            "refusing to guess which one to instrument"
        )
    text = text.replace(ANCHOR, ANCHOR + f"        self.{MARKER}()\n", 1)

    # Append the method to the class that owns load_weights.
    anchor_idx = text.index("    def load_weights(self")
    end_idx = text.index("\n    def _finalize_moe(self)", anchor_idx)
    return text[:end_idx] + "\n" + METHOD.rstrip("\n") + text[end_idx:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="vllm/models/deepseek_v4 directory")
    parser.add_argument(
        "--check",
        action="store_true",
        help="report whether the instrumentation is present; do not write",
    )
    args = parser.parse_args(argv)

    path = target_file(args.root)
    text = path.read_text()

    if args.check:
        print(f"{PREFIX} {path}: {'PATCHED' if is_patched(text) else 'UNPATCHED'}")
        return 0

    if is_patched(text):
        print(f"{PREFIX} already applied; nothing to do")
        return 0

    path.write_text(apply(text))
    print(f"{PREFIX} instrumented {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
