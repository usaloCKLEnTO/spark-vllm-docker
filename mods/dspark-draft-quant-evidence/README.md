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
DSpark draft stage mtp.0 routed_experts quantization: method=Mxfp4MoEMethod draft_quantization=deepseek_v4_fp8 expert_dtype=fp4 moe_quant_algo=<none> scale_fmt=ue8m0
DSpark draft stage mtp.0 shared_experts quantization: method=Fp8LinearMethod
```

It reads already-constructed attributes and formats strings. It selects no
kernel, changes no dtype, allocates nothing, and moves no weight — DSpark
behaviour is identical with and without it. The call sits after
`_finalize_moe()` and before the existing `DSpark draft model loaded: N params`
line.

`method=` is the decisive field: it is the class the runtime actually selected
for that layer. `moe_quant_algo` is the switch that chooses it — the checkpoint
sets none, and an absent value is what selects `Mxfp4MoEMethod` over
`ModelOptNvFp4FusedMoE`, so it is reported as `<none>` rather than as a bare
`moe_quant_algo=` that would read like a parse failure.

Anything it cannot resolve is reported as `UNKNOWN` (or `ABSENT` for a missing
module) rather than guessed, and both shipped contracts forbid those tokens —
so a runtime this mod does not understand fails the gate instead of quietly
passing it.

### Where the values come from

Verified against the reviewed runtime class, not assumed. There is **no**
`self.quant_config` on `DSparkDeepseekV4ForCausalLM`; an earlier revision read
one, which made every context field `UNKNOWN` and would have failed the gate on
an instrumented run.

| Field | Source |
| --- | --- |
| `method` | `self.model.layers[i].ffn.experts` / `.shared_experts` → `.quant_method` |
| `draft_quantization` | `self.draft_model_config.quantization` — the draft's own `ModelConfig` |
| `expert_dtype` | `self.config.expert_dtype`, the same `getattr(..., "fp4")` default `load_weights` uses |
| `moe_quant_algo`, `scale_fmt` | `self.config.quantization_config`, the dict `DeepseekV4FP8Config` reads |

The injected code lives in `evidence_method.py` as real importable source, so
`tests/test_dspark_draft_quant_evidence_mod.py` drives the exact code that gets
injected — at the real 0731 shape, pinned by
`tests/fixtures/dspark-draft-config-0731.json` — and asserts the emitted lines
satisfy both shipped contracts.

## Applying it safely

Idempotence is decided on the **complete post-state**, never a substring: the
exact call line must appear once *and* the full method text must match
`evidence_method.py`. A stale variant, a half-application, or the name in a
comment reports `PARTIAL` and is refused rather than mistaken for done. The
result is compiled before anything is written, and the write is an atomic
same-directory replace, so a refused or failed apply leaves the file
byte-identical.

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
