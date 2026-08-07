#!/usr/bin/env python3
"""The reporting method injected into DSpark's model class.

Kept as real, importable source rather than a string inside the patcher, so the
tests exercise the exact code that gets injected instead of a copy of it. The
patcher reads the function below, indents it, and inserts it into
``DSparkDeepseekV4ForCausalLM``.

Attribute sources, all verified against the reviewed runtime class
(``vllm/models/deepseek_v4/nvidia/dspark.py``) rather than assumed:

  * ``self.draft_model_config`` -- the DRAFT's own ``ModelConfig``; its
    ``quantization`` field is the draft's resolved quantization method.
  * ``self.config`` -- ``draft_model_config.hf_config``. ``expert_dtype`` is
    read with the same ``getattr(..., "fp4")`` default ``load_weights`` itself
    uses, and ``quantization_config`` is the dict
    ``DeepseekV4FP8Config._resolve_moe_overrides`` reads ``moe_quant_algo``
    from. An absent/empty ``moe_quant_algo`` is what selects the native
    ``Mxfp4MoEMethod`` over ``ModelOptNvFp4FusedMoE``, so empty is a real
    value here and is reported as ``moe_quant_algo=<none>``.
  * ``self.model.layers[i].ffn`` -- the constructed MoE, whose ``experts`` and
    ``shared_experts`` carry the ``quant_method`` actually selected. That class
    name is the decisive evidence; everything else is context.

There is no ``self.quant_config`` on this class. Reading one produced
``UNKNOWN`` for every context field, which both contracts forbid -- the gate
would have failed on instrumented runs.
"""

from __future__ import annotations


def _log_draft_quant_evidence(self) -> None:
    """Report THIS model's resolved expert quantization, per mtp stage.

    Read-only. The draft resolves its quantization silently and every nearby
    message is `info_once`, so the target's identical lines suppress the
    draft's; without this the draft's path is absent from the log.
    """
    from vllm.logger import init_logger

    evidence_logger = init_logger("vllm.models.deepseek_v4.dspark_evidence")

    def method_name(module) -> str:
        if module is None:
            return "ABSENT"
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            return type(quant_method).__name__
        # The mega-MoE routed experts are a plain nn.Module that never goes
        # through `get_quant_method`, so they carry no `quant_method` at all --
        # the quantization is materialized directly in their parameters. The
        # module's own type IS the resolved implementation there.
        if hasattr(module, "w13_weight") and hasattr(module, "w13_weight_scale"):
            return type(module).__name__
        return "UNKNOWN"

    def packing(module) -> str:
        """The routed experts' materialized packing, as MX-vs-NVFP4 evidence.

        MXFP4 stores one E8M0 scale per 32 weights; NVFP4 uses 16-element
        blocks with FP8-E4M3 scales and a second global scale. Reading the
        block size off the draft's OWN parameters therefore separates them
        without trusting any name.
        """
        weight = getattr(module, "w13_weight", None)
        scale = getattr(module, "w13_weight_scale", None)
        if weight is None or scale is None:
            return (
                "scale_kind=UNKNOWN scale_block=UNKNOWN "
                "weight_dtype=UNKNOWN scale_dtype=UNKNOWN"
            )

        block = "UNKNOWN"
        try:
            # w13_weight packs two FP4 values per byte, so the unpacked width
            # is twice the stored one. Report a block size ONLY when the
            # division is exact and both widths are positive -- a floor
            # division would turn a nonsense width like 223 into a
            # respectable-looking 32.
            packed_width = int(weight.shape[-1])
            scale_width = int(scale.shape[-1])
            if packed_width > 0 and scale_width > 0:
                unpacked_width = packed_width * 2
                if unpacked_width % scale_width == 0:
                    block = unpacked_width // scale_width
        except Exception:
            block = "UNKNOWN"

        return (
            f"scale_kind={getattr(scale, 'quant_method', None) or 'UNKNOWN'} "
            f"scale_block={block} "
            f"weight_dtype={getattr(weight, 'dtype', None) or 'UNKNOWN'} "
            f"scale_dtype={getattr(scale, 'dtype', None) or 'UNKNOWN'}"
        )

    hf_config = getattr(self, "config", None)
    draft_model_config = getattr(self, "draft_model_config", None)

    draft_quantization = getattr(draft_model_config, "quantization", None) or "UNKNOWN"
    expert_dtype = getattr(hf_config, "expert_dtype", None) or "UNKNOWN"
    quantization_config = getattr(hf_config, "quantization_config", None)
    if isinstance(quantization_config, dict):
        # Absent/empty is the native path; report it explicitly rather than
        # emitting a bare `moe_quant_algo=` that reads like a parse failure.
        moe_quant_algo = (quantization_config.get("moe_quant_algo") or "").upper()
        moe_quant_algo = moe_quant_algo or "<none>"
        scale_fmt = quantization_config.get("scale_fmt") or "UNKNOWN"
    else:
        moe_quant_algo = "UNKNOWN"
        scale_fmt = "UNKNOWN"

    for stage, layer in enumerate(self.model.layers):
        ffn = getattr(layer, "ffn", None)
        routed = getattr(ffn, "experts", None) if ffn is not None else None
        shared = getattr(ffn, "shared_experts", None) if ffn is not None else None
        evidence_logger.info(
            "DSpark draft stage mtp.%d routed_experts quantization: "
            "method=%s %s draft_quantization=%s expert_dtype=%s "
            "moe_quant_algo=%s scale_fmt=%s",
            stage,
            method_name(routed),
            packing(routed),
            draft_quantization,
            expert_dtype,
            moe_quant_algo,
            scale_fmt,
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
