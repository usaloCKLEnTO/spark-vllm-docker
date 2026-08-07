#!/usr/bin/env python3
"""The reporting pass injected into DSpark's model class.

Kept as real, importable source rather than a string inside the patcher, so the
tests exercise the exact code that gets injected instead of a copy of it. The
patcher reads the two functions below, indents them, and inserts them into
``DSparkDeepseekV4ForCausalLM``.

TWO functions, because the evidence is destroyed by the thing it describes.
``DeepseekV4MegaMoEExperts.finalize_weights()`` transforms the loader-side
parameters into MegaMoE views and then drops them --
``self.w13_weight = None; self.w13_weight_scale = None`` -- so nothing after
``self._finalize_moe()`` can read the packing geometry. Reporting must still
happen AFTER finalization, so that a reported stage is one that finalized
successfully. Hence:

  * ``_capture_draft_quant_evidence`` runs immediately BEFORE
    ``self._finalize_moe()`` and snapshots the geometry as immutable strings;
  * ``_log_draft_quant_evidence`` runs immediately AFTER it and reports that
    snapshot.

The snapshot holds formatted text only -- no tensors, no references that could
keep freed storage alive.

Attribute sources, all verified against the reviewed runtime class rather than
assumed:

  * ``self.draft_model_config`` -- the DRAFT's own ``ModelConfig``; its
    ``quantization`` field is the draft's resolved quantization method.
  * ``self.config`` -- ``draft_model_config.hf_config``. ``expert_dtype`` is
    read with the same ``getattr(..., "fp4")`` default ``load_weights`` itself
    uses, and ``quantization_config`` is the dict
    ``DeepseekV4FP8Config._resolve_moe_overrides`` reads ``moe_quant_algo``
    from. An absent/empty ``moe_quant_algo`` is what selects the native
    ``Mxfp4MoEMethod`` over ``ModelOptNvFp4FusedMoE``, so empty is a real
    value here and is reported as ``moe_quant_algo=<none>``.
  * ``self.model.layers[i].ffn`` -- the constructed MoE. ``shared_experts``
    carries a ``quant_method``; the mega-MoE ``experts`` is a plain
    ``nn.Module`` that never goes through ``get_quant_method`` and carries
    none, so its own type is the resolved implementation and the packing
    geometry is what pins it to MX.

There is no ``self.quant_config`` on this class.
"""

from __future__ import annotations


def _capture_draft_quant_evidence(self) -> None:
    """Snapshot the routed experts' packing BEFORE finalization destroys it.

    Read-only: reads shapes and dtypes, formats strings, stores text. Must run
    immediately before ``self._finalize_moe()``, which drops the parameters
    this reads.
    """

    def packing(module) -> str:
        if module is None:
            return (
                "scale_kind=ABSENT scale_block=ABSENT "
                "weight_dtype=ABSENT scale_dtype=ABSENT"
            )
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

    def method_name(module) -> str:
        if module is None:
            return "ABSENT"
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            return type(quant_method).__name__
        # The mega-MoE routed experts never go through `get_quant_method`, so
        # they carry no quant_method at all -- the module's own type IS the
        # resolved implementation there.
        return type(module).__name__

    def unwrap(experts):
        """Resolve ffn.experts to the module that actually holds the evidence.

        DeepseekV4MoE has exactly two branches (model.py:672-675). With
        use_mega_moe FALSE -- the observed path here -- it calls the FusedMoE
        factory, which returns a MoERunner wrapping the real module at
        `.routed_experts`; the quant_method and the packing parameters live
        there, not on the wrapper. With use_mega_moe TRUE it assigns
        DeepseekV4MegaMoEExperts directly, unwrapped.

        Returns (module, path) so the emitted line states which shape was
        found. An unrecognised wrapper resolves to None rather than being
        guessed at, so the gate refuses it.
        """
        if experts is None:
            return None, "ABSENT"
        name = type(experts).__name__
        if hasattr(experts, "routed_experts"):
            inner = experts.routed_experts
            if inner is None:
                return None, f"{name}.routed_experts=None"
            return inner, f"{name}.routed_experts:{type(inner).__name__}"
        # Direct, unwrapped experts: only accepted when the module actually
        # carries the weights we describe.
        if hasattr(experts, "w13_weight") and hasattr(experts, "w13_weight_scale"):
            return experts, f"direct:{name}"
        return None, f"UNKNOWN-wrapper:{name}"

    snapshot = []
    for layer in self.model.layers:
        ffn = getattr(layer, "ffn", None)
        experts = getattr(ffn, "experts", None) if ffn is not None else None
        module, path = unwrap(experts)
        snapshot.append((method_name(module), packing(module), path))
    # Literal, not a module constant: only these function bodies are
    # injected into dspark.py, so anything defined beside them here would
    # be an undefined global there -- and compile() cannot see that.
    setattr(self, "_dspark_quant_evidence", tuple(snapshot))


def _log_draft_quant_evidence(self) -> None:
    """Report the captured evidence, per mtp stage, after finalization.

    Runs immediately AFTER `self._finalize_moe()`, so a stage reported here is
    one that finalized successfully -- but the routed geometry is read from the
    pre-finalization snapshot, because finalization drops those parameters.
    """
    from vllm.logger import init_logger

    evidence_logger = init_logger("vllm.models.deepseek_v4.dspark_evidence")

    def shared_method_name(module) -> str:
        if module is None:
            return "ABSENT"
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            return type(quant_method).__name__
        projection = getattr(module, "down_proj", None)
        projection_method = getattr(projection, "quant_method", None)
        if projection_method is not None:
            return type(projection_method).__name__
        return "UNKNOWN"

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

    # A missing or short snapshot means the capture pass did not run for this
    # stage; report that rather than inventing a value.
    snapshot = getattr(self, "_dspark_quant_evidence", ()) or ()
    unresolved = (
        "UNKNOWN",
        "scale_kind=UNKNOWN scale_block=UNKNOWN "
        "weight_dtype=UNKNOWN scale_dtype=UNKNOWN",
        "UNKNOWN",
    )

    for stage, layer in enumerate(self.model.layers):
        routed_method, routed_packing, experts_path = (
            snapshot[stage] if stage < len(snapshot) else unresolved
        )
        evidence_logger.info(
            "DSpark draft stage mtp.%d routed_experts quantization: "
            "method=%s experts_path=%s %s draft_quantization=%s expert_dtype=%s "
            "moe_quant_algo=%s scale_fmt=%s",
            stage,
            routed_method,
            experts_path,
            routed_packing,
            draft_quantization,
            expert_dtype,
            moe_quant_algo,
            scale_fmt,
        )
        ffn = getattr(layer, "ffn", None)
        shared = getattr(ffn, "shared_experts", None) if ffn is not None else None
        evidence_logger.info(
            "DSpark draft stage mtp.%d shared_experts quantization: method=%s",
            stage,
            shared_method_name(shared),
        )
