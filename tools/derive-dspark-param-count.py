#!/usr/bin/env python3
"""Derive the DSpark draft's expected loaded-parameter total from a checkpoint.

`check-dspark-startup-evidence.py` can assert an exact loaded-parameter total as
its expert-coverage evidence, because dropping either expert family from any
stage changes that total. This script produces the number, so the contract's
`draft_param_count.expected` is derived rather than hand-picked -- and shows the
counterfactual totals, so a reader can see the number actually discriminates.

It replays the destination-name mapping in
`vllm/models/deepseek_v4/nvidia/dspark.py::load_weights` over the checkpoint's
safetensors headers. Headers only: no tensor bytes are read, no GPU is touched,
and the running server is not disturbed.

The mapping being replayed, for each `mtp.{stage}.{rest}` checkpoint tensor:
  * head-stack names go to `model.{rest}`, everything else to
    `model.layers.{stage}.{rest}`;
  * `.scale` becomes `.weight_scale` for routed expert scales and
    `.weight_scale_inv` otherwise;
  * routed experts collapse through the expert mapping onto `experts.w13_*` /
    `experts.w2_*`;
  * shared `w1`/`w3` stack onto `shared_experts.gate_up_proj`, shared `w2`
    becomes `shared_experts.down_proj`.

A routed weight that matches no expert mapping is counted as SKIPPED -- that is
the silent path defect (1) takes, and it must be zero.

Usage:
    tools/derive-dspark-param-count.py <snapshot-dir> [--num-routed-experts 256]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import struct
import sys
from pathlib import Path

HEAD_PREFIXES = (
    "norm.",
    "hc_head_fn",
    "hc_head_base",
    "hc_head_scale",
    "markov_head.",
    "confidence_head.",
)
EXPERT_SCALE_RE = re.compile(r"\.experts\.\d+\.w[123]\.scale$")
STAGE_RE = re.compile(r"mtp\.(\d+)\.(.*)")


def read_mtp_names(snapshot: str) -> list[str]:
    """Every `mtp.*` tensor name, read from safetensors headers alone."""
    shards = sorted(glob.glob(snapshot + "/model-*-of-*.safetensors"))
    if not shards:
        raise SystemExit(f"no model-*-of-*.safetensors shards under {snapshot}")
    names: list[str] = []
    for shard in shards:
        with open(shard, "rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
        names += [
            key
            for key in header
            if key != "__metadata__" and key.startswith("mtp.")
        ]
    return names


def replay(
    names: list[str],
    num_routed_experts: int,
    *,
    drop_shared_w1w3: bool = False,
    drop_routed: bool = False,
    mapping: str = "fused",
) -> tuple[set[str], int]:
    """Return (destination param names, silently skipped routed weights).

    `mapping` selects which expert mapping `dspark.py::load_weights` builds,
    which it decides from `first_layer.ffn.use_mega_moe` (dspark.py:428):

      fused -- use_mega_moe FALSE, the observed path on this deployment.
               `fused_moe_make_expert_params_mapping` delegates to
               `RoutedExperts.build_expert_params_mapping`, whose destination
               names carry the wrapper segment: `experts.routed_experts.w13_`.
      mega  -- use_mega_moe TRUE. `make_deepseek_v4_expert_params_mapping`
               targets the module directly: `experts.w13_`.

    The two differ in NAMES, not in count -- both collapse a stage's routed
    weights onto four destinations. That is why an earlier mega-mapping replay
    returned the right total for the wrong reason, so the mapping is selected
    explicitly rather than assumed.
    """
    prefix = "experts.routed_experts." if mapping == "fused" else "experts."
    expert_mapping = (
        []
        if drop_routed
        else [
            (
                f"{prefix}w13_" if shard_id in ("w1", "w3") else f"{prefix}w2_",
                f"experts.{expert_id}.{weight_name}.",
            )
            for expert_id in range(num_routed_experts)
            for shard_id, weight_name in (("w1", "w1"), ("w2", "w2"), ("w3", "w3"))
        ]
    )
    stacked = [("attn.fused_wqa_wkv", "attn.wq_a"), ("attn.fused_wqa_wkv", "attn.wkv")]
    if not drop_shared_w1w3:
        stacked = [("gate_up_proj", "w1"), ("gate_up_proj", "w3")] + stacked

    loaded: set[str] = set()
    skipped = 0
    for raw in names:
        match = STAGE_RE.match(raw)
        if match is None:
            continue
        stage, rest = int(match.group(1)), match.group(2)
        if rest.startswith(("main_proj.", "main_norm.")) or rest.startswith(
            HEAD_PREFIXES
        ):
            name = f"model.{rest}"
        else:
            name = f"model.layers.{stage}.{rest}"

        if name.endswith(".scale"):
            suffix = (
                ".weight_scale"
                if EXPERT_SCALE_RE.search(name)
                else ".weight_scale_inv"
            )
            name = name[: -len(".scale")] + suffix

        if ".experts." in name:
            for param_name, weight_name in expert_mapping:
                if weight_name in name:
                    loaded.add(name.replace(weight_name, param_name))
                    break
            else:
                skipped += 1
            continue

        is_layer_param = name.startswith("model.layers.")
        for param_name, weight_name in stacked:
            if is_layer_param and weight_name in name:
                loaded.add(name.replace(weight_name, param_name))
                break
        else:
            if "attn_sink" in name:
                loaded.add(name)
                continue
            if drop_shared_w1w3 and re.search(r"\.shared_experts\.w[13]\b", name):
                skipped += 1
                continue
            if ".shared_experts.w2" in name:
                name = name.replace(".shared_experts.w2", ".shared_experts.down_proj")
            if name.endswith(".ffn.gate.bias"):
                name = name.replace(".ffn.gate.bias", ".ffn.gate.e_score_correction_bias")
            loaded.add(name)
    return loaded, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("snapshot", help="checkpoint snapshot directory")
    parser.add_argument("--num-routed-experts", type=int, default=256)
    parser.add_argument(
        "--mapping",
        choices=("fused", "mega"),
        default="fused",
        help="which expert mapping load_weights builds (default: fused, the "
        "observed use_mega_moe=false path)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON on stdout")
    args = parser.parse_args(argv)

    names = read_mtp_names(args.snapshot)
    healthy, skipped = replay(names, args.num_routed_experts, mapping=args.mapping)
    no_shared, _ = replay(
        names, args.num_routed_experts, drop_shared_w1w3=True, mapping=args.mapping
    )
    no_routed, _ = replay(
        names, args.num_routed_experts, drop_routed=True, mapping=args.mapping
    )

    per_stage: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for stage in sorted({int(m.group(1)) for n in names if (m := STAGE_RE.match(n))}):
        prefix = f"model.layers.{stage}."
        per_stage[f"mtp.{stage}"] = {
            "routed": sum(
                1 for p in healthy if p.startswith(prefix) and ".ffn.experts." in p
                and ".shared_experts." not in p
            ),
            "shared": sum(
                1 for p in healthy if p.startswith(prefix) and ".shared_experts." in p
            ),
        }

    result = {
        # HF snapshot dirs are named for the revision, so the fixture this
        # produces is tied to the exact checkpoint it was derived from.
        "model_revision": Path(args.snapshot.rstrip("/")).name,
        "expert_mapping": args.mapping,
        "checkpoint_mtp_tensors": len(names),
        "silently_skipped_routed_weights": skipped,
        "expected_param_count": len(healthy),
        "counterfactual_missing_shared_w1w3": len(no_shared),
        "counterfactual_missing_routed_mapping": len(no_routed),
        "per_stage_expert_params": dict(per_stage),
    }

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    print(f"checkpoint mtp tensors            : {result['checkpoint_mtp_tensors']}")
    print(f"silently skipped routed weights   : {skipped}")
    for stage, fams in sorted(result["per_stage_expert_params"].items()):
        print(
            f"  {stage}: routed={fams['routed']} shared={fams['shared']} params"
        )
    print(f"expected_param_count              : {result['expected_param_count']}")
    print("counterfactuals (these must differ, or the count proves nothing):")
    print(f"  missing shared w1/w3 mappings   : {result['counterfactual_missing_shared_w1w3']}")
    print(f"  missing routed expert mapping   : {result['counterfactual_missing_routed_mapping']}")

    if skipped:
        print(
            "[derive-dspark-param-count ERROR] routed weights matched no expert "
            "mapping; this checkpoint would silently lose experts.",
            file=sys.stderr,
        )
        return 1
    if len({result["expected_param_count"],
            result["counterfactual_missing_shared_w1w3"],
            result["counterfactual_missing_routed_mapping"]}) != 3:
        print(
            "[derive-dspark-param-count ERROR] a defect would not change the "
            "total, so the count is not usable as coverage evidence.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
