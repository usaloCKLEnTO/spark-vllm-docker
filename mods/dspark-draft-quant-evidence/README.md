# DSpark draft quantization evidence

Makes the DSpark draft state its own resolved quantization, per `mtp` stage.

## What is wrong without it

The 0731 runtime resolves the draft's expert quantization and then never says
what it chose. `DeepseekV4FP8Config.get_quant_method` picks between the native
`Mxfp4MoEMethod` and the target-inherited `ModelOptNvFp4FusedMoE` for every
`RoutedExperts` layer, and logs nothing either way. Every nearby message —
`Using B12xExperts`, `expert_dtype resolved to 'fp4'`, the B12X quant-mode
warning — is `logger.info_once`, so the target's identical lines fire first and
suppress the draft's.

The result is a startup log in which the draft's path is simply **absent**. It
cannot be confirmed and it cannot be refuted, which is precisely the state the
evidence gate exists to refuse. There is no honest way to close that gap by
reading harder: the engine's own `quantization=` field sits *outside*
`SpeculativeConfig(...)` and describes the target, so treating it as the
draft's is a mis-attribution, not evidence.

That matters because this is exactly where the known slow path lives. Upstream
vLLM PR #49133 — the draft inheriting the target's ModelOpt NVFP4 path — closed
without merging, and its symptom is 1–4% acceptance with no error anywhere.

## What it changes

One read-only reporting pass at the end of the draft's own `load_weights`, in
`vllm/models/deepseek_v4/nvidia/dspark.py`, where the model being described is
unambiguously the draft. For each stage it prints the resolved quantization
method of both expert families:

```
DSpark draft stage mtp.0 routed_experts quantization: method=Mxfp4MoEMethod expert_dtype=fp4 moe_quant_algo= is_scale_e8m0=True
DSpark draft stage mtp.0 shared_experts quantization: method=Fp8LinearMethod
```

It reads already-constructed attributes and formats strings. It selects no
kernel, changes no dtype, allocates nothing, and moves no weight — DSpark
behaviour is identical with and without it. The call sits after
`_finalize_moe()` and before the existing `DSpark draft model loaded: N params`
line.

Anything it cannot resolve is reported as `UNKNOWN` (or `ABSENT` for a missing
module) rather than guessed, and both shipped contracts forbid those tokens —
so a runtime this mod does not understand fails the gate instead of quietly
passing it.

## Why it is a mod and not a tool

`tools/` holds read-only checks run against a live deployment. This one has to
run *inside* the runtime to see the draft's constructed layers, so it is a
patch to the installed package like any other mod.

## Applying it

```bash
mods/dspark-draft-quant-evidence/run.sh
```

The patcher is idempotent and refuses to guess: if its anchor
(`self._finalize_moe()`) is missing, or appears more than once, it exits
non-zero and asks to be re-derived rather than force-applying against a runtime
that has moved.

```bash
# report only, change nothing
mods/dspark-draft-quant-evidence/patch_draft_quant_evidence.py --check \
  /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4
```

## Consumers

Both `tools/dspark-evidence-0731-{engine,worker}.yaml` **require** the lines
this mod emits. Against a stock image they fail on `draft_quantization` and
`required:draft_quant_reported` — the correct result, because the draft's path
really is unproven there.
